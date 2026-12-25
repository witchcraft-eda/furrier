//! Cepstrum (`real_cepstrum`, `complex_cepstrum`), causal minimum-phase reconstruction
//! (`minimum_phase_from_magnitude`), bandlimited Fourier resampling (`resample_fft`),
//! and exact sub-sample [`fractional_delay`].

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{FftPlan, RfftPlan};

use crate::SpectralError;
use crate::phase::unwrap_phase_in_place;

/// Compute the real cepstrum `c[n] = IFFT(ln(|FFT(x)|))` of a real-valued sequence.
///
/// Magnitude bins below `1e-300` are clamped to `1e-300` to keep the logarithm finite.
///
/// ```rust
/// use furrier_spectral::real_cepstrum;
///
/// let imp = [1.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// let rc = real_cepstrum(&imp).unwrap();
/// assert!(rc.iter().all(|&v| v.abs() < 1e-12));
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty.
pub fn real_cepstrum<F: Float>(signal: &[F]) -> Result<Vec<F>, SpectralError> {
    let n = signal.len();
    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "real_cepstrum requires a non-empty signal".into(),
        });
    }

    let rfft = RfftPlan::<f64>::new(n)?;
    let x64: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let spec = rfft.forward(&x64)?;

    let log_mag: Vec<Complex<f64>> = spec
        .iter()
        .map(|z| {
            let mag = z.re.hypot(z.im).max(1e-300);
            Complex::new(mag.ln(), 0.0)
        })
        .collect();

    let ceps = rfft.inverse_normalized(&log_mag)?;
    Ok(ceps.into_iter().map(F::from_f64).collect())
}

/// Compute the complex cepstrum `(cceps, ndelay)` of a real-valued sequence, returning the
/// integer sample delay `ndelay` (positive for a causal right-shift `x[n - ndelay]`) whose
/// linear phase ramp `-2 * pi * k * ndelay / N` is removed before inverse transforming.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty.
pub fn complex_cepstrum<F: Float>(signal: &[F]) -> Result<(Vec<F>, isize), SpectralError> {
    let n = signal.len();
    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "complex_cepstrum requires a non-empty signal".into(),
        });
    }

    let fft = FftPlan::<f64>::new(n)?;
    let x64: Vec<Complex<f64>> = signal
        .iter()
        .map(|v| Complex::new(v.to_f64(), 0.0))
        .collect();
    let spec = fft.forward(&x64)?;

    let mut phases: Vec<f64> = spec.iter().map(|z| z.im.atan2(z.re)).collect();
    unwrap_phase_in_place(&mut phases);

    // Estimate integer delay so the unwrapped phase crosses 0 at Nyquist (omega = pi).
    let ndelay = if n >= 2 {
        let nyq_phase = if n.is_multiple_of(2) {
            phases[n / 2]
        } else {
            f64::midpoint(phases[n / 2], phases[n / 2 + 1])
        };

        (-nyq_phase / core::f64::consts::PI).round() as isize
    } else {
        0
    };

    let mut log_spec = Vec::with_capacity(n);
    for (k, (&z, &ph)) in spec.iter().zip(phases.iter()).enumerate() {
        let mag = z.re.hypot(z.im).max(1e-300);
        let lin_ramp = core::f64::consts::TAU * (ndelay as f64) * (k as f64) / (n as f64);
        log_spec.push(Complex::new(mag.ln(), ph + lin_ramp));
    }

    let ceps = fft.inverse_normalized(&log_spec)?;
    let out: Vec<F> = ceps.into_iter().map(|z| F::from_f64(z.re)).collect();

    Ok((out, ndelay))
}

/// Reconstruct a real causal minimum-phase impulse response of length `output_len` from a
/// one-sided target magnitude spectrum `mag_spectrum` (length `output_len / 2 + 1`).
///
/// Uses the Oppenheim–Schafer Hilbert-cepstrum method: computes the real cepstrum from
/// `ln(|H(k)|)`, doubles strictly causal quefrencies `1..output_len/2`, zeroes anti-causal
/// quefrencies, exponentiates in the frequency domain, and transforms back to the time domain.
///
/// ```rust
/// use furrier_core::rfft;
/// use furrier_spectral::minimum_phase_from_magnitude;
///
/// // Reconstruct minimum-phase impulse response matching a smooth low-pass magnitude target.
/// let n = 64;
/// let mag: Vec<f64> = (0..=n / 2).map(|k| 1.0 / (1.0 + (k as f64 / 8.0).powi(2)).sqrt()).collect();
/// let h = minimum_phase_from_magnitude(&mag, n).unwrap();
/// let got_mag: Vec<f64> = rfft(&h).unwrap().iter().map(|z| z.norm()).collect();
/// assert!((got_mag[0] - mag[0]).abs() < 1e-6);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `output_len == 0` or any magnitude entry is
/// negative or non-finite, or [`SpectralError::LengthMismatch`] if
/// `mag_spectrum.len() != output_len / 2 + 1`.
pub fn minimum_phase_from_magnitude<F: Float>(
    mag_spectrum: &[F],
    output_len: usize,
) -> Result<Vec<F>, SpectralError> {
    if output_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "minimum_phase_from_magnitude requires output_len >= 1".into(),
        });
    }

    let expected = output_len / 2 + 1;
    if mag_spectrum.len() != expected {
        return Err(SpectralError::LengthMismatch {
            expected,
            actual: mag_spectrum.len(),
        });
    }

    let mut log_mag = Vec::with_capacity(expected);
    for &m in mag_spectrum {
        let mv = m.to_f64();
        if !mv.is_finite() || mv < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "magnitude spectrum values must be finite and non-negative".into(),
            });
        }
        log_mag.push(Complex::new(mv.max(1e-300).ln(), 0.0));
    }

    let rfft = RfftPlan::<f64>::new(output_len)?;
    let mut ceps = rfft.inverse_normalized(&log_mag)?;

    // Apply causal minimum-phase lifter:
    //   c_min[0] = c[0]
    //   c_min[1 .. ceil(N/2)] = 2 * c[k]
    //   c_min[N/2] = c[N/2] (when N is even)
    //   c_min[N/2 + 1 ..] = 0
    let half = output_len / 2;
    let even = output_len.is_multiple_of(2);
    let double_end = if even { half } else { half + 1 };

    for v in &mut ceps[1..double_end] {
        *v *= 2.0;
    }

    let zero_start = half + 1;
    if zero_start < output_len {
        ceps[zero_start..].fill(0.0);
    }

    let min_log_spec = rfft.forward(&ceps)?;
    let min_spec: Vec<Complex<f64>> = min_log_spec
        .iter()
        .map(|z| {
            let r = z.re.exp();
            let (s, c) = z.im.sin_cos();
            Complex::new(r * c, r * s)
        })
        .collect();

    let h = rfft.inverse_normalized(&min_spec)?;
    Ok(h.into_iter().map(F::from_f64).collect())
}

/// Bandlimited Fourier-domain resampling of a real periodic signal to `num_samples` samples
/// (matching `scipy.signal.resample`).
///
/// Preserves DC, splits the Nyquist bin symmetrically when upsampling/downsampling even
/// lengths, and scales output amplitude by `num_samples / signal.len()`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal.is_empty()` or `num_samples == 0`.
pub fn resample_fft<F: Float>(signal: &[F], num_samples: usize) -> Result<Vec<F>, SpectralError> {
    let n_in = signal.len();
    if n_in == 0 || num_samples == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "resample_fft requires non-empty input and num_samples >= 1".into(),
        });
    }

    if n_in == num_samples {
        return Ok(signal.to_vec());
    }

    let rfft_in = RfftPlan::<F>::new(n_in)?;
    let rfft_out = RfftPlan::<F>::new(num_samples)?;
    let spec_in = rfft_in.forward(signal)?;

    let mut spec_out = vec![Complex::new(F::ZERO, F::ZERO); rfft_out.spectrum_len()];
    let n_min = n_in.min(num_samples);
    let copy_len = n_min / 2 + 1;
    spec_out[..copy_len].copy_from_slice(&spec_in[..copy_len]);

    // SciPy Nyquist splitting when the smaller length is even
    if n_min.is_multiple_of(2) {
        let nyq = n_min / 2;
        if num_samples > n_in {
            let half = F::from_f64(0.5);
            spec_out[nyq] = Complex::new(spec_out[nyq].re * half, spec_out[nyq].im * half);
        } else if n_in > num_samples {
            let two = F::from_f64(2.0);
            spec_out[nyq] = Complex::new(spec_out[nyq].re * two, spec_out[nyq].im * two);
        }
    }

    let mut out = rfft_out.inverse(&spec_out)?;
    let scale = F::from_f64(1.0 / (n_in as f64));
    for v in &mut out {
        *v *= scale;
    }

    Ok(out)
}

/// Bandlimited Fourier-domain resampling of a complex periodic signal to `num_samples` samples
/// (matching `scipy.signal.resample` for complex inputs).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal.is_empty()` or `num_samples == 0`.
pub fn resample_fft_complex<F: Float>(
    signal: &[Complex<F>],
    num_samples: usize,
) -> Result<Vec<Complex<F>>, SpectralError> {
    let n_in = signal.len();
    if n_in == 0 || num_samples == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "resample_fft_complex requires non-empty input and num_samples >= 1".into(),
        });
    }

    if n_in == num_samples {
        return Ok(signal.to_vec());
    }

    let fft_in = FftPlan::<F>::new(n_in)?;
    let fft_out = FftPlan::<F>::new(num_samples)?;
    let spec_in = fft_in.forward(signal)?;

    let mut spec_out = vec![Complex::new(F::ZERO, F::ZERO); num_samples];
    let n_min = n_in.min(num_samples);
    let pos_count = n_min.div_ceil(2);
    let neg_count = n_min - pos_count;

    spec_out[..pos_count].copy_from_slice(&spec_in[..pos_count]);
    if neg_count > 0 {
        spec_out[num_samples - neg_count..].copy_from_slice(&spec_in[n_in - neg_count..]);
    }

    // Split Nyquist component evenly when the smaller length is even
    if n_min.is_multiple_of(2) {
        let nyq = n_min / 2;
        let half = F::from_f64(0.5);
        if num_samples > n_in {
            let half_nyq = Complex::new(spec_in[nyq].re * half, spec_in[nyq].im * half);
            spec_out[nyq] = half_nyq;
            spec_out[num_samples - nyq] = half_nyq;
        } else if n_in > num_samples {
            let sum = spec_in[nyq] + spec_in[n_in - nyq];
            spec_out[nyq] = Complex::new(sum.re * half, sum.im * half);
        }
    }

    let mut out = fft_out.inverse(&spec_out)?;
    let scale = F::from_f64(1.0 / (n_in as f64));
    for z in &mut out {
        *z = Complex::new(z.re * scale, z.im * scale);
    }

    Ok(out)
}

/// Apply an exact Fourier-domain circular fractional delay of `delay_samples` samples to a
/// real-valued periodic signal (`y[n] = x[(n - delay_samples) mod N]`).
///
/// Positive `delay_samples` delays (shifts right); negative advances (shifts left).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or `delay_samples` is non-finite.
pub fn fractional_delay<F: Float>(signal: &[F], delay_samples: F) -> Result<Vec<F>, SpectralError> {
    let n = signal.len();
    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "fractional_delay requires a non-empty signal".into(),
        });
    }

    let delay = delay_samples.to_f64();
    if !delay.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "delay_samples must be finite".into(),
        });
    }

    if delay == 0.0 || n == 1 {
        return Ok(signal.to_vec());
    }

    let rfft = RfftPlan::<F>::new(n)?;
    let mut spec = rfft.forward(signal)?;
    let even = n.is_multiple_of(2);
    let last = spec.len() - 1;

    for (k, slot) in spec.iter_mut().enumerate().skip(1) {
        let angle_pi = -2.0 * (k as f64) * delay / (n as f64);
        let (s, c) = angle_pi.rem_euclid(2.0).sin_cos_pi();
        if even && k == last {
            // Preserve purely real Nyquist bin on even lengths
            *slot = Complex::new(F::from_f64(slot.re.to_f64() * c), F::ZERO);
        } else {
            let phase = Complex::new(F::from_f64(c), F::from_f64(s));
            *slot *= phase;
        }
    }

    Ok(rfft.inverse_normalized(&spec)?)
}
