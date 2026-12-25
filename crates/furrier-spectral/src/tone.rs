//! Single-tone DFT evaluation: Reinsch-stabilized Goertzel, exact piecewise-linear Filon
//! Fourier quadrature, reusable harmonic Filon plans, and uniform waveform resampling.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};

use crate::SpectralError;

/// Generalized Goertzel algorithm using Reinsch's stabilized two-branch recurrence to
/// evaluate the exact unnormalized DFT at an arbitrary (integer or fractional) frequency bin
/// `target_bin`:
///
/// `X(k) = sum_{n=0}^{N-1} samples[n] * exp(-i * 2*pi * target_bin * n / N)`.
///
/// Uses the `lambda = 4 sin^2(w/2)` difference recurrence for `cos(w) >= 0` (near DC) and
/// the `mu = 4 cos^2(w/2)` sum recurrence for `cos(w) < 0` (near Nyquist), avoiding the
/// catastrophic cancellation suffered by the textbook `2 cos(w)` recurrence on long records.
/// Runs in `O(N)` time and `O(1)` memory.
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples` is empty or `target_bin` is non-finite.
pub fn goertzel<F: Float>(samples: &[F], target_bin: F) -> Result<Complex<F>, SpectralError> {
    let n = samples.len();
    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "goertzel requires at least 1 sample".into(),
        });
    }

    let k_f64 = target_bin.to_f64();
    if !k_f64.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "target_bin must be finite".into(),
        });
    }

    let n_f64 = n as f64;
    let half_angle_pi = k_f64 / n_f64;
    let (sin_half, cos_half) = half_angle_pi.sin_cos_pi();
    let sin_w = 2.0 * sin_half * cos_half;
    let cos_w = cos_half * cos_half - sin_half * sin_half;

    let (inner_re, inner_im) = if cos_w >= 0.0 {
        let lam = 4.0 * sin_half * sin_half;
        let mut s = 0.0_f64;
        let mut delta = 0.0_f64;

        for &x in samples {
            delta = x.to_f64() + delta - lam * s;
            s += delta;
        }

        (delta - 0.5 * lam * s, sin_w * s)
    } else {
        let mu = 4.0 * cos_half * cos_half;
        let mut s = 0.0_f64;
        let mut sigma = 0.0_f64;

        for &x in samples {
            sigma = x.to_f64() - sigma + mu * s;
            s = sigma - s;
        }

        (0.5 * mu * s - sigma, sin_w * s)
    };

    // X(k) = exp(-i * 2*pi * k) * (exp(i*w) * s_{N-1} - s_{N-2})
    let (sin_nk, cos_nk) = (2.0 * k_f64).sin_cos_pi();
    let re = cos_nk * inner_re + sin_nk * inner_im;
    let im = cos_nk * inner_im - sin_nk * inner_re;

    Ok(Complex::new(F::from_f64(re), F::from_f64(im)))
}

/// Evaluate the unnormalized DFT at `freq_hz` for uniformly sampled data at `sample_rate_hz`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `samples` is empty, `sample_rate_hz` is
/// non-positive or non-finite, or `freq_hz` is non-finite.
pub fn goertzel_freq<F: Float>(
    samples: &[F],
    freq_hz: F,
    sample_rate_hz: F,
) -> Result<Complex<F>, SpectralError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    if !freq_hz.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "freq_hz must be finite".into(),
        });
    }

    let bin = F::from_f64(freq_hz.to_f64() * (samples.len() as f64) / sample_rate_hz.to_f64());
    goertzel(samples, bin)
}

/// Exact basis integral `W_1(theta) = integral_0^1 u * exp(-i * theta * u) du`.
///
/// Uses a 4-term Taylor expansion for `|theta| < 0.05` (full `f64` machine precision,
/// zero cancellation) and the exact trigonometric closed form otherwise.
#[inline]
fn filon_w1(theta: f64) -> Complex64 {
    if theta.abs() < 0.05 {
        let t2 = theta * theta;
        let re = 0.5 + t2 * (-0.125 + t2 * ((1.0 / 144.0) - t2 / 5760.0));
        let im =
            theta * (-(1.0 / 3.0) + t2 * ((1.0 / 30.0) + t2 * (-(1.0 / 840.0) + t2 / 45360.0)));
        Complex64::new(re, im)
    } else {
        let (s, c) = theta.sin_cos();
        let half_s = (0.5 * theta).sin();
        let one_minus_c = 2.0 * half_s * half_s;
        let inv_t2 = 1.0 / (theta * theta);
        let re = (theta * s - one_minus_c) * inv_t2;
        let im = (theta * c - s) * inv_t2;
        Complex64::new(re, im)
    }
}

/// Exact Filon quadrature weights `(w0, w1)` for integrating a piecewise-linear segment
/// `v(t) = (1 - u)*v0 + u*v1` over `[t0, t1]` against `exp(-i * 2*pi * freq_hz * (t - t_ref))`:
///
/// `integral_{t0}^{t1} v(t) * exp(-i * 2*pi*freq_hz*(t - t_ref)) dt = w0 * v0 + w1 * v1`.
#[inline]
fn filon_segment_weights(t0: f64, t1: f64, t_ref: f64, freq_hz: f64) -> (Complex64, Complex64) {
    let dt = t1 - t0;
    if dt == 0.0 {
        return (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
    }

    let theta = core::f64::consts::TAU * freq_hz * dt;
    let w1_basis = filon_w1(theta);
    let (s0, c0) = (-2.0 * freq_hz * (t0 - t_ref)).sin_cos_pi();
    let (s1, c1) = (-2.0 * freq_hz * (t1 - t_ref)).sin_cos_pi();
    let e0 = Complex64::new(c0, s0);
    let e1 = Complex64::new(c1, s1);

    let w0 = e1 * Complex64::new(w1_basis.re, -w1_basis.im) * dt;
    let w1 = e0 * w1_basis * dt;
    (w0, w1)
}

fn validate_monotonic_times(times: &[f64]) -> Result<f64, SpectralError> {
    if times.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "waveform requires at least 2 time samples".into(),
        });
    }

    if !times[0].is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "timestamps must be finite".into(),
        });
    }

    for i in 1..times.len() {
        if !times[i].is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "timestamps must be finite".into(),
            });
        }

        if times[i] < times[i - 1] {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "timestamps must be monotonically non-decreasing (times[{}]={} < times[{}]={})",
                    i,
                    times[i],
                    i - 1,
                    times[i - 1]
                ),
            });
        }
    }

    let dur = times[times.len() - 1] - times[0];
    if !dur.is_finite() || dur <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "time span must be positive and finite".into(),
        });
    }

    Ok(dur)
}

/// Single-frequency complex peak phasor
/// `(2 / T) * integral (v(t) - mean) * exp(-i * 2*pi*f*(t - t0)) dt`
/// over a non-uniformly sampled waveform `(times, values)` using exact piecewise-linear
/// Filon integration with compensated accumulation.
///
/// For a pure sinusoid `A * cos(2*pi*f*(t - t0) + phi)` integrated over an integer number of
/// periods, this returns `A * exp(i * phi)`. Unlike midpoint/trapezoidal quadrature, Filon
/// quadrature integrates the piecewise-linear interpolant of `(times, values)` analytically
/// at every frequency without high-frequency step-size attenuation.
///
/// # Errors
///
/// Rejects mismatched slice lengths, fewer than 2 samples, non-finite frequency, non-finite
/// or non-monotonic timestamps, or non-positive total duration.
pub fn fourier_tone(
    times: &[f64],
    values: &[f64],
    freq_hz: f64,
    remove_mean: bool,
) -> Result<Complex64, SpectralError> {
    if times.len() != values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: values.len(),
        });
    }

    let span = validate_monotonic_times(times)?;
    if !freq_hz.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "freq_hz must be finite".into(),
        });
    }

    let t0 = times[0];

    let mean = if remove_mean {
        let mut sum_v = Accumulator::<f64, Neumaier>::new();

        for i in 1..times.len() {
            let dt = times[i] - times[i - 1];
            if dt > 0.0 {
                sum_v.add_product(f64::midpoint(values[i], values[i - 1]), dt);
            }
        }

        sum_v.total() / span
    } else {
        0.0
    };

    let mut re = Accumulator::<f64, Neumaier>::new();
    let mut im = Accumulator::<f64, Neumaier>::new();

    for i in 1..times.len() {
        let dt = times[i] - times[i - 1];
        if dt == 0.0 {
            continue;
        }

        let v0 = values[i - 1] - mean;
        let v1 = values[i] - mean;
        let (w0, w1) = filon_segment_weights(times[i - 1], times[i], t0, freq_hz);

        re.add_product(w0.re, v0);
        re.add_product(w1.re, v1);
        im.add_product(w0.im, v0);
        im.add_product(w1.im, v1);
    }

    Ok(Complex64::new(
        2.0 * re.total() / span,
        2.0 * im.total() / span,
    ))
}

/// Extract a steady-state single-tone peak phasor over an exact integer number of
/// periods of `freq_hz` from the tail of a non-uniform transient waveform (skipping
/// the initial `skip_frac` fraction of the trace).
///
/// Linearly interpolates an exact boundary sample at `t_start = t_end - n_cycles / freq_hz`
/// so the integration interval spans an exact integer number of cycles with zero truncation
/// leakage.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != values.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 samples are provided, timestamps are
/// non-finite, non-monotonic, or have non-positive duration, or `freq_hz` is non-positive or
/// non-finite.
pub fn fourier_tone_steady_tail(
    times: &[f64],
    values: &[f64],
    freq_hz: f64,
    skip_frac: f64,
) -> Result<Complex64, SpectralError> {
    if times.len() != values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: values.len(),
        });
    }

    let total_span = validate_monotonic_times(times)?;
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "freq_hz must be positive and finite".into(),
        });
    }

    let t_end = times[times.len() - 1];
    let t_min = times[0] + total_span * skip_frac.clamp(0.0, 0.95);
    let avail = (t_end - t_min).max(0.0);
    let n_cycles = (avail * freq_hz).floor();
    let t_start = if n_cycles >= 1.0 {
        (t_end - n_cycles / freq_hz).max(times[0])
    } else {
        t_min
    };

    let idx = times.partition_point(|&t| t < t_start);

    if idx == 0 || (idx < times.len() && (times[idx] - t_start).abs() <= 1e-15 * total_span) {
        let start = idx.min(times.len() - 2);
        return fourier_tone(&times[start..], &values[start..], freq_hz, true);
    }

    if idx >= times.len() {
        return fourier_tone(
            &times[times.len() - 2..],
            &values[times.len() - 2..],
            freq_hz,
            true,
        );
    }

    // Linearly interpolate exact boundary sample at `t_start` between `idx - 1` and `idx`.
    let t_lo = times[idx - 1];
    let t_hi = times[idx];
    let frac = if t_hi > t_lo {
        (t_start - t_lo) / (t_hi - t_lo)
    } else {
        0.0
    };
    let v_start = values[idx - 1] + frac * (values[idx] - values[idx - 1]);

    let tail_len = 1 + (times.len() - idx);
    let mut sub_times = Vec::with_capacity(tail_len);
    let mut sub_vals = Vec::with_capacity(tail_len);
    sub_times.push(t_start);
    sub_vals.push(v_start);
    sub_times.extend_from_slice(&times[idx..]);
    sub_vals.extend_from_slice(&values[idx..]);

    fourier_tone(&sub_times, &sub_vals, freq_hz, true)
}

/// Precomputed exact piecewise-linear Filon harmonic quadrature plan over a fixed
/// non-uniform timestamp grid `times[0..M]`.
///
/// Setup takes `O(max_harmonic * M)` once; evaluating each node waveform against all
/// harmonics `0..=max_harmonic` is then a linear `O(max_harmonic * M)` dot product with
/// zero trigonometric calls—ideal for multi-node SPICE PSS / transient harmonic analysis.
///
/// Entry `k` of [`Self::eval`] returns the exact double-sided Fourier series coefficient:
///
/// `c_k = (1 / period) * integral v(t) * exp(-i * 2*pi * k * (t - t_ref) / period) dt`
///
/// so `c_0` is the real DC average and `2 * c_k` (`k >= 1`) is the single-sided peak phasor.
#[derive(Clone, Debug)]
pub struct FilonHarmonicPlan {
    sample_len: usize,
    period: f64,
    t_ref: f64,
    dc_weights: Vec<f64>,
    harmonic_weights: Vec<Vec<Complex64>>,
}

impl FilonHarmonicPlan {
    /// Construct a Filon harmonic quadrature plan over `times` with fundamental `period`
    /// and harmonics `1..=max_harmonic`, referencing phase to `t_ref = 0.0`.
    ///
    /// # Errors
    ///
    /// Rejects non-monotonic or non-finite timestamps, fewer than 2 samples, or non-positive
    /// / non-finite `period`.
    pub fn new(times: &[f64], period: f64, max_harmonic: usize) -> Result<Self, SpectralError> {
        Self::with_time_origin(times, period, max_harmonic, 0.0)
    }

    /// Construct a Filon harmonic quadrature plan with an explicit phase reference `t_ref`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if fewer than 2 timestamps are provided,
    /// timestamps are non-finite, non-monotonic, or have non-positive duration, `period` is
    /// non-positive or non-finite, or `t_ref` is non-finite.
    pub fn with_time_origin(
        times: &[f64],
        period: f64,
        max_harmonic: usize,
        t_ref: f64,
    ) -> Result<Self, SpectralError> {
        validate_monotonic_times(times)?;

        if !period.is_finite() || period <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "period must be positive and finite".into(),
            });
        }

        if !t_ref.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "t_ref must be finite".into(),
            });
        }

        let len = times.len();
        let inv_period = 1.0 / period;
        let mut dc_weights = vec![0.0_f64; len];

        for i in 0..len - 1 {
            let dt = times[i + 1] - times[i];
            let half = 0.5 * dt * inv_period;
            dc_weights[i] += half;
            dc_weights[i + 1] += half;
        }

        let mut harmonic_weights = Vec::with_capacity(max_harmonic);

        for k in 1..=max_harmonic {
            let freq_hz = (k as f64) * inv_period;
            let mut wk = vec![Complex64::new(0.0, 0.0); len];

            for i in 0..len - 1 {
                let (w0, w1) = filon_segment_weights(times[i], times[i + 1], t_ref, freq_hz);
                wk[i] += w0 * inv_period;
                wk[i + 1] += w1 * inv_period;
            }

            harmonic_weights.push(wk);
        }

        Ok(Self {
            sample_len: len,
            period,
            t_ref,
            dc_weights,
            harmonic_weights,
        })
    }

    /// Number of time samples expected in each waveform passed to [`Self::eval`].
    #[must_use]
    #[inline]
    pub fn sample_len(&self) -> usize {
        self.sample_len
    }

    /// Fundamental period in seconds.
    #[must_use]
    #[inline]
    pub fn period(&self) -> f64 {
        self.period
    }

    /// Phase reference time `t_ref` in seconds.
    #[must_use]
    #[inline]
    pub fn time_origin(&self) -> f64 {
        self.t_ref
    }

    /// Highest harmonic order computed (`0` means DC only).
    #[must_use]
    #[inline]
    pub fn max_harmonic(&self) -> usize {
        self.harmonic_weights.len()
    }

    /// Evaluate Fourier series coefficients `c[0..=max_harmonic]` into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `values.len() != self.sample_len()` or
    /// `out.len() != self.max_harmonic() + 1`.
    pub fn eval_into(&self, values: &[f64], out: &mut [Complex64]) -> Result<(), SpectralError> {
        if values.len() != self.sample_len {
            return Err(SpectralError::LengthMismatch {
                expected: self.sample_len,
                actual: values.len(),
            });
        }

        let expected_out = self.harmonic_weights.len() + 1;
        if out.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: out.len(),
            });
        }

        let mut dc = Accumulator::<f64, Neumaier>::new();
        for (&w, &v) in self.dc_weights.iter().zip(values.iter()) {
            dc.add_product(w, v);
        }
        out[0] = Complex64::new(dc.total(), 0.0);

        for (slot, wk) in out[1..].iter_mut().zip(self.harmonic_weights.iter()) {
            let mut re = Accumulator::<f64, Neumaier>::new();
            let mut im = Accumulator::<f64, Neumaier>::new();

            for (w, &v) in wk.iter().zip(values.iter()) {
                re.add_product(w.re, v);
                im.add_product(w.im, v);
            }

            *slot = Complex64::new(re.total(), im.total());
        }

        Ok(())
    }

    /// Evaluate and return Fourier series coefficients `c[0..=max_harmonic]`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `values.len() != self.sample_len()`.
    pub fn eval(&self, values: &[f64]) -> Result<Vec<Complex64>, SpectralError> {
        let mut out = vec![Complex64::new(0.0, 0.0); self.harmonic_weights.len() + 1];
        self.eval_into(values, &mut out)?;
        Ok(out)
    }

    /// Evaluate and return single-sided peak phasors `[c_0, 2*c_1, ..., 2*c_H]` so that
    /// a pure sinusoid `A * cos(2*pi*k*(t - t_ref)/T + phi)` yields magnitude `A` at index `k`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `values.len() != self.sample_len()`.
    pub fn eval_peak_phasors(&self, values: &[f64]) -> Result<Vec<Complex64>, SpectralError> {
        let mut out = self.eval(values)?;

        for c in out.iter_mut().skip(1) {
            *c = Complex64::new(2.0 * c.re, 2.0 * c.im);
        }

        Ok(out)
    }
}

/// Resample a non-uniform piecewise-linear waveform `(times, values)` onto `count`
/// uniformly spaced half-open periodic points `t_k = t_start + k * (t_end - t_start) / count`
/// for `k = 0..count`.
///
/// Endpoints outside `[times[0], times[last]]` are clamped to the boundary values.
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 input points, non-monotonic or non-finite
/// timestamps, `count == 0`, or `t_end <= t_start`.
pub fn resample_uniform(
    times: &[f64],
    values: &[f64],
    t_start: f64,
    t_end: f64,
    count: usize,
) -> Result<Vec<f64>, SpectralError> {
    if times.len() != values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: values.len(),
        });
    }

    validate_monotonic_times(times)?;

    if count == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "resample_uniform count must be at least 1".into(),
        });
    }

    if !t_start.is_finite() || !t_end.is_finite() || t_end <= t_start {
        return Err(SpectralError::InvalidParameter {
            message: "resample_uniform requires finite t_end > t_start".into(),
        });
    }

    let n = times.len();
    let span = t_end - t_start;
    let dt = span / (count as f64);
    let mut out = Vec::with_capacity(count);
    let mut cursor = times.partition_point(|&t| t <= t_start).saturating_sub(1);

    for k in 0..count {
        let tk = t_start + (k as f64) * dt;

        if tk <= times[0] {
            out.push(values[0]);
            continue;
        }
        if tk >= times[n - 1] {
            out.push(values[n - 1]);
            continue;
        }

        while cursor + 1 < n && times[cursor + 1] < tk {
            cursor += 1;
        }

        let t0 = times[cursor];
        let t1 = times[cursor + 1];
        if t1 > t0 {
            let frac = (tk - t0) / (t1 - t0);
            out.push(values[cursor] + frac * (values[cursor + 1] - values[cursor]));
        } else {
            out.push(values[cursor]);
        }
    }

    Ok(out)
}
