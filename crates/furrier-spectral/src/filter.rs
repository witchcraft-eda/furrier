//! Digital IIR filter design and zero-allocation second-order-section (SOS) filtering,
//! zero-phase forward-backward filtering ([`SosFilter::filtfilt`]), Parks–McClellan
//! equiripple linear-phase FIR design ([`remez_fir`]), and polyphase rational resampling
//! ([`PolyphaseResampler`], [`resample_poly`]).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{LN_10, PI};

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};

use crate::SpectralError;
use crate::window::bessel_i0e;

// ============================================================================
// Public types: IIR filter specifications & SOS sections
// ============================================================================

/// Frequency-band specification for digital IIR filter design.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FilterBand {
    /// Low-pass filter with cutoff frequency in Hz (`0 < fc < fs / 2`).
    Lowpass(f64),
    /// High-pass filter with cutoff frequency in Hz (`0 < fc < fs / 2`).
    Highpass(f64),
    /// Band-pass filter passing `[low_hz, high_hz]` (`0 < low_hz < high_hz < fs / 2`).
    Bandpass {
        /// Lower passband edge frequency in Hz.
        low_hz: f64,
        /// Upper passband edge frequency in Hz.
        high_hz: f64,
    },
    /// Band-stop (notch) filter attenuating `[low_hz, high_hz]` (`0 < low_hz < high_hz < fs / 2`).
    Bandstop {
        /// Lower stopband edge frequency in Hz.
        low_hz: f64,
        /// Upper stopband edge frequency in Hz.
        high_hz: f64,
    },
}

/// Classical analog-prototype family for bilinear IIR filter synthesis.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IirDesign {
    /// Maximally flat passband magnitude response.
    Butterworth,
    /// Equiripple passband with peak-to-peak passband ripple `ripple_db > 0`.
    Chebyshev1 {
        /// Maximum passband ripple in decibels (`> 0`).
        ripple_db: f64,
    },
    /// Maximally flat passband with equiripple stopband attenuation `stop_atten_db > 0`.
    Chebyshev2 {
        /// Minimum stopband attenuation in decibels (`> 0`).
        stop_atten_db: f64,
    },
    /// Cauer / elliptic filter with equiripple passband and stopband (`0 < ripple_db < stop_atten_db`).
    Elliptic {
        /// Maximum passband ripple in decibels (`> 0`).
        ripple_db: f64,
        /// Minimum stopband attenuation in decibels (`> ripple_db`).
        stop_atten_db: f64,
    },
    /// Maximally flat group delay (Bessel–Thomson) filter with phase-normalized cutoff.
    Bessel,
}

/// Normalized second-order (biquad) IIR section with `a0 = 1`:
///
/// `H(z) = (b0 + b1 * z^-1 + b2 * z^-2) / (1 + a1 * z^-1 + a2 * z^-2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SosSection<F> {
    /// Feedforward coefficient `b0`.
    pub b0: F,
    /// Feedforward coefficient `b1`.
    pub b1: F,
    /// Feedforward coefficient `b2`.
    pub b2: F,
    /// Feedback coefficient `a1` (normalized to `a0 = 1`).
    pub a1: F,
    /// Feedback coefficient `a2` (normalized to `a0 = 1`).
    pub a2: F,
}

/// Cascaded second-order-section (biquad) IIR filter using Transposed Direct Form II state.
///
/// Sample-by-sample and slice processing methods ([`Self::process_sample`],
/// [`Self::process_in_place`], [`Self::process_into`]) perform zero heap allocations.
#[derive(Clone, Debug, PartialEq)]
pub struct SosFilter<F> {
    sections: Vec<SosSection<F>>,
    z1: Vec<F>,
    z2: Vec<F>,
}

impl<F> SosFilter<F> {
    /// Borrow the cascaded normalized second-order sections.
    #[must_use]
    #[inline]
    pub fn sections(&self) -> &[SosSection<F>] {
        &self.sections
    }
}

impl<F: Float> SosFilter<F> {
    /// Construct a filter directly from normalized [`SosSection`] stages with zero initial state.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sections` is empty or any coefficient is
    /// non-finite.
    pub fn new(sections: Vec<SosSection<F>>) -> Result<Self, SpectralError> {
        if sections.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "SosFilter requires at least one biquad section".into(),
            });
        }

        for (idx, s) in sections.iter().enumerate() {
            if !s.b0.is_finite()
                || !s.b1.is_finite()
                || !s.b2.is_finite()
                || !s.a1.is_finite()
                || !s.a2.is_finite()
            {
                return Err(SpectralError::InvalidParameter {
                    message: format!("SOS section {idx} contains non-finite coefficients"),
                });
            }
        }

        let count = sections.len();

        Ok(Self {
            sections,
            z1: vec![F::ZERO; count],
            z2: vec![F::ZERO; count],
        })
    }

    /// Synthesize a digital IIR filter as cascaded second-order sections via analog prototype,
    /// frequency-band transformation, bilinear mapping, and nearest conjugate-pair SOS pairing.
    ///
    /// For [`FilterBand::Bandpass`] and [`FilterBand::Bandstop`], the resulting digital filter
    /// has total order `2 * order` (`order` second-order sections).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `order == 0`, `sample_rate_hz` is
    /// non-positive or non-finite, band cutoffs lie outside `(0, sample_rate_hz / 2)` (or
    /// `low_hz >= high_hz`), design ripple/attenuation parameters are invalid, or synthesis
    /// exceeds floating-point precision.
    pub fn design(
        design: IirDesign,
        order: usize,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> Result<Self, SpectralError> {
        validate_iir_spec(design, order, band, sample_rate_hz)?;

        let proto = match design {
            IirDesign::Butterworth => butterworth_prototype(order),
            IirDesign::Chebyshev1 { ripple_db } => chebyshev1_prototype(order, ripple_db)?,
            IirDesign::Chebyshev2 { stop_atten_db } => chebyshev2_prototype(order, stop_atten_db)?,
            IirDesign::Elliptic {
                ripple_db,
                stop_atten_db,
            } => elliptic_prototype(order, ripple_db, stop_atten_db)?,
            IirDesign::Bessel => bessel_prototype(order)?,
        };

        let analog = transform_analog_band(proto, band, sample_rate_hz)?;
        let digital = bilinear_zpk(analog)?;
        let sos_f64 = zpk2sos(&digital)?;

        let sections: Vec<SosSection<F>> = sos_f64
            .into_iter()
            .map(|s| SosSection {
                b0: F::from_f64(s.b0),
                b1: F::from_f64(s.b1),
                b2: F::from_f64(s.b2),
                a1: F::from_f64(s.a1),
                a2: F::from_f64(s.a2),
            })
            .collect();

        Self::new(sections)
    }

    /// Convenience constructor for a Butterworth IIR filter.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] under the same conditions as [`Self::design`].
    pub fn butterworth(
        order: usize,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> Result<Self, SpectralError> {
        Self::design(IirDesign::Butterworth, order, band, sample_rate_hz)
    }

    /// Convenience constructor for a Chebyshev Type I IIR filter with `ripple_db` passband ripple.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] under the same conditions as [`Self::design`].
    pub fn chebyshev1(
        order: usize,
        ripple_db: f64,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> Result<Self, SpectralError> {
        Self::design(
            IirDesign::Chebyshev1 { ripple_db },
            order,
            band,
            sample_rate_hz,
        )
    }

    /// Convenience constructor for a Chebyshev Type II IIR filter with `stop_atten_db` minimum
    /// stopband attenuation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] under the same conditions as [`Self::design`].
    pub fn chebyshev2(
        order: usize,
        stop_atten_db: f64,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> Result<Self, SpectralError> {
        Self::design(
            IirDesign::Chebyshev2 { stop_atten_db },
            order,
            band,
            sample_rate_hz,
        )
    }

    /// Convenience constructor for an Elliptic (Cauer) IIR filter with `ripple_db` passband ripple
    /// and `stop_atten_db` minimum stopband attenuation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] under the same conditions as [`Self::design`].
    pub fn elliptic(
        order: usize,
        ripple_db: f64,
        stop_atten_db: f64,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> Result<Self, SpectralError> {
        Self::design(
            IirDesign::Elliptic {
                ripple_db,
                stop_atten_db,
            },
            order,
            band,
            sample_rate_hz,
        )
    }

    /// Convenience constructor for a phase-normalized Bessel–Thomson IIR filter.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] under the same conditions as [`Self::design`].
    pub fn bessel(
        order: usize,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> Result<Self, SpectralError> {
        Self::design(IirDesign::Bessel, order, band, sample_rate_hz)
    }

    /// Clear all internal Transposed Direct Form II delay states to zero.
    pub fn reset(&mut self) {
        self.z1.fill(F::ZERO);
        self.z2.fill(F::ZERO);
    }

    /// Initialize internal states to the exact steady-state step response (`sosfilt_zi * x0`)
    /// for a constant input `x0`, eliminating startup transients.
    pub fn set_steady_state(&mut self, x0: F) {
        let mut stage_in = x0.to_f64();

        for (i, s) in self.sections.iter().enumerate() {
            let b0 = s.b0.to_f64();
            let b1 = s.b1.to_f64();
            let b2 = s.b2.to_f64();
            let a1 = s.a1.to_f64();
            let a2 = s.a2.to_f64();

            let denom = 1.0 + a1 + a2;
            if denom.abs() <= 1e-15 {
                self.z1[i] = F::ZERO;
                self.z2[i] = F::ZERO;
                stage_in = 0.0;
                continue;
            }

            let zi1 = (b1 + b2 - b0 * (a1 + a2)) / denom;
            let zi2 = (b2 * (1.0 + a1) - a2 * (b0 + b1)) / denom;

            self.z1[i] = F::from_f64(zi1 * stage_in);
            self.z2[i] = F::from_f64(zi2 * stage_in);

            stage_in *= (b0 + b1 + b2) / denom;
        }
    }

    /// Process a single sample through the cascaded biquad stages without heap allocation.
    #[inline]
    pub fn process_sample(&mut self, x: F) -> F {
        let mut acc = x;

        for ((s, z1), z2) in self
            .sections
            .iter()
            .zip(self.z1.iter_mut())
            .zip(self.z2.iter_mut())
        {
            let y = s.b0 * acc + *z1;
            let next_z1 = s.b1 * acc - s.a1 * y + *z2;
            let next_z2 = s.b2 * acc - s.a2 * y;

            *z1 = next_z1;
            *z2 = next_z2;
            acc = y;
        }

        acc
    }

    /// Filter `samples` in place without heap allocation.
    pub fn process_in_place(&mut self, samples: &mut [F]) {
        for sample in samples.iter_mut() {
            *sample = self.process_sample(*sample);
        }
    }

    /// Filter `input` into `output` without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != output.len()`.
    pub fn process_into(&mut self, input: &[F], output: &mut [F]) -> Result<(), SpectralError> {
        if input.len() != output.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        for (dst, &src) in output.iter_mut().zip(input.iter()) {
            *dst = self.process_sample(src);
        }

        Ok(())
    }

    /// Filter `input` and return the output in a newly allocated vector.
    #[must_use]
    pub fn filter(&mut self, input: &[F]) -> Vec<F> {
        let mut output = Vec::with_capacity(input.len());

        for &x in input {
            output.push(self.process_sample(x));
        }

        output
    }

    /// Evaluate the exact digital frequency response `H(exp(j * 2 * pi * f / sample_rate_hz))`
    /// at each frequency in `freqs_hz`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or if any frequency in `freqs_hz` is non-finite.
    pub fn freqz(
        &self,
        freqs_hz: &[F],
        sample_rate_hz: F,
    ) -> Result<Vec<Complex<F>>, SpectralError> {
        let fs = sample_rate_hz.to_f64();
        if !fs.is_finite() || fs <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            });
        }

        let mut response = Vec::with_capacity(freqs_hz.len());

        for &freq in freqs_hz {
            let f = freq.to_f64();
            if !f.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "freqs_hz must contain only finite frequencies".into(),
                });
            }

            let norm_f = f / fs;
            let (s1, c1) = Float::sin_cos_pi(-2.0 * norm_f);
            let (s2, c2) = Float::sin_cos_pi(-4.0 * norm_f);
            let z_inv1 = Complex64::new(c1, s1);
            let z_inv2 = Complex64::new(c2, s2);

            let mut h = Complex64::ONE;

            for s in &self.sections {
                let num = Complex64::new(s.b0.to_f64(), 0.0)
                    + z_inv1 * s.b1.to_f64()
                    + z_inv2 * s.b2.to_f64();
                let den = Complex64::ONE + z_inv1 * s.a1.to_f64() + z_inv2 * s.a2.to_f64();
                h *= num / den;
            }

            response.push(Complex::new(F::from_f64(h.re), F::from_f64(h.im)));
        }

        Ok(response)
    }

    /// Apply zero-phase forward-backward filtering to `input` without mutating this filter's state.
    ///
    /// Uses odd-reflection boundary extension of length `min(3 * (2 * num_sections + 1), n - 1)`
    /// together with exact steady-state `sosfilt_zi` initialization on both passes so constant
    /// and linear signals pass without edge transients and passband tones experience zero phase
    /// shift.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if any input sample is non-finite.
    pub fn filtfilt(&self, input: &[F]) -> Result<Vec<F>, SpectralError> {
        if input.is_empty() {
            return Ok(Vec::new());
        }

        for &sample in input {
            if !sample.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "filtfilt input must contain only finite samples".into(),
                });
            }
        }

        let n = input.len();
        let default_pad = 3 * (2 * self.sections.len() + 1);
        let edge = default_pad.min(n - 1);

        let x_first = input[0].to_f64();
        let x_last = input[n - 1].to_f64();
        let mut padded = Vec::with_capacity(n + 2 * edge);

        for k in (1..=edge).rev() {
            padded.push(2.0 * x_first - input[k].to_f64());
        }

        for &v in input {
            padded.push(v.to_f64());
        }

        for k in 1..=edge {
            padded.push(2.0 * x_last - input[n - 1 - k].to_f64());
        }

        let sections_f64: Vec<SosSection<f64>> = self
            .sections
            .iter()
            .map(|s| SosSection {
                b0: s.b0.to_f64(),
                b1: s.b1.to_f64(),
                b2: s.b2.to_f64(),
                a1: s.a1.to_f64(),
                a2: s.a2.to_f64(),
            })
            .collect();

        let mut work = SosFilter::<f64>::new(sections_f64)?;

        work.set_steady_state(padded[0]);
        work.process_in_place(&mut padded);

        padded.reverse();
        work.set_steady_state(padded[0]);
        work.process_in_place(&mut padded);
        padded.reverse();

        let out: Vec<F> = padded[edge..edge + n]
            .iter()
            .map(|&v| F::from_f64(v))
            .collect();

        Ok(out)
    }
}

// ============================================================================
// Internal analog prototype, band transform, bilinear, and SOS pairing helpers
// ============================================================================

struct Zpk {
    zeros: Vec<Complex64>,
    poles: Vec<Complex64>,
    gain: f64,
}

fn validate_iir_spec(
    design: IirDesign,
    order: usize,
    band: FilterBand,
    sample_rate_hz: f64,
) -> Result<(), SpectralError> {
    if order == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "IIR filter order must be at least 1".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    let nyq = 0.5 * sample_rate_hz;

    match band {
        FilterBand::Lowpass(fc) | FilterBand::Highpass(fc) => {
            if !fc.is_finite() || fc <= 0.0 || fc >= nyq {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "cutoff frequency {fc} Hz must lie strictly inside (0, {nyq})"
                    ),
                });
            }
        }
        FilterBand::Bandpass { low_hz, high_hz } | FilterBand::Bandstop { low_hz, high_hz } => {
            if !low_hz.is_finite()
                || !high_hz.is_finite()
                || low_hz <= 0.0
                || low_hz >= high_hz
                || high_hz >= nyq
            {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "band edges ({low_hz}, {high_hz}) Hz must satisfy 0 < low_hz < high_hz < {nyq}"
                    ),
                });
            }
        }
    }

    match design {
        IirDesign::Butterworth | IirDesign::Bessel => {}
        IirDesign::Chebyshev1 { ripple_db } => {
            if !ripple_db.is_finite() || ripple_db <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Chebyshev Type I ripple_db must be positive and finite".into(),
                });
            }
        }
        IirDesign::Chebyshev2 { stop_atten_db } => {
            if !stop_atten_db.is_finite() || stop_atten_db <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Chebyshev Type II stop_atten_db must be positive and finite".into(),
                });
            }
        }
        IirDesign::Elliptic {
            ripple_db,
            stop_atten_db,
        } => {
            if !ripple_db.is_finite()
                || ripple_db <= 0.0
                || !stop_atten_db.is_finite()
                || stop_atten_db <= ripple_db
            {
                return Err(SpectralError::InvalidParameter {
                    message: "Elliptic filter requires finite 0 < ripple_db < stop_atten_db".into(),
                });
            }
        }
    }

    Ok(())
}

/// Compute `Re(prod(num_factors) / prod(den_factors))` with interleaved scaling so large
/// orders remain well within `f64` exponent range.
fn interleaved_real_ratio(num_factors: &[Complex64], den_factors: &[Complex64]) -> f64 {
    let mut acc = Complex64::ONE;
    let common = num_factors.len().min(den_factors.len());

    for (&n, &d) in num_factors.iter().zip(den_factors.iter()) {
        acc *= n / d;
    }

    for &f in &num_factors[common..] {
        acc *= f;
    }

    for &f in &den_factors[common..] {
        acc /= f;
    }

    acc.re
}

fn butterworth_prototype(order: usize) -> Zpk {
    let mut poles = Vec::with_capacity(order);
    let denom = (2 * order) as f64;

    for m in 0..order {
        let angle_pi = ((2 * m + order + 1) as f64) / denom;
        let (sin_t, cos_t) = Float::sin_cos_pi(angle_pi);
        poles.push(Complex64::new(cos_t, sin_t));
    }

    Zpk {
        zeros: Vec::new(),
        poles,
        gain: 1.0,
    }
}

fn chebyshev1_prototype(order: usize, ripple_db: f64) -> Result<Zpk, SpectralError> {
    let eps_sq = Elementary::exp_m1(0.1 * ripple_db * LN_10);
    if !eps_sq.is_finite() || eps_sq <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type I ripple_db overflows f64 range".into(),
        });
    }

    let eps = Elementary::sqrt(eps_sq);
    let mu = Elementary::asinh(1.0 / eps) / (order as f64);
    let sinh_mu = Elementary::sinh(mu);
    let cosh_mu = Elementary::cosh(mu);

    let mut poles = Vec::with_capacity(order);
    let mut neg_poles = Vec::with_capacity(order);
    let denom = (2 * order) as f64;

    for m in 0..order {
        let angle_pi = ((2 * m + 1) as f64) / denom;
        let (sin_phi, cos_phi) = Float::sin_cos_pi(angle_pi);
        let p = Complex64::new(-sinh_mu * sin_phi, cosh_mu * cos_phi);
        poles.push(p);
        neg_poles.push(-p);
    }

    let prod_neg_p = interleaved_real_ratio(&neg_poles, &[]);
    let dc_gain = if order.is_multiple_of(2) {
        1.0 / Elementary::sqrt(1.0 + eps_sq)
    } else {
        1.0
    };
    let gain = prod_neg_p * dc_gain;

    if !gain.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type I prototype gain overflowed f64".into(),
        });
    }

    Ok(Zpk {
        zeros: Vec::new(),
        poles,
        gain,
    })
}

fn chebyshev2_prototype(order: usize, stop_atten_db: f64) -> Result<Zpk, SpectralError> {
    let inv_de_sq = Elementary::exp_m1(0.1 * stop_atten_db * LN_10);
    if !inv_de_sq.is_finite() || inv_de_sq <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type II stop_atten_db overflows f64 range".into(),
        });
    }

    let inv_de = Elementary::sqrt(inv_de_sq);
    let mu = Elementary::asinh(inv_de) / (order as f64);
    let sinh_mu = Elementary::sinh(mu);
    let cosh_mu = Elementary::cosh(mu);

    let denom = (2 * order) as f64;
    let half = order / 2;

    let mut zeros = Vec::with_capacity(2 * half);
    let mut neg_zeros = Vec::with_capacity(2 * half);

    for m in 0..half {
        let angle_pi = ((2 * m + 1) as f64) / denom;
        let cos_phi = Float::cos_pi(angle_pi);
        let imag = 1.0 / cos_phi;
        let z_pos = Complex64::new(0.0, imag);
        let z_neg = Complex64::new(0.0, -imag);

        zeros.push(z_pos);
        zeros.push(z_neg);
        neg_zeros.push(-z_pos);
        neg_zeros.push(-z_neg);
    }

    let mut poles = Vec::with_capacity(order);
    let mut neg_poles = Vec::with_capacity(order);

    for m in 0..order {
        let angle_pi = ((2 * m + 1) as f64) / denom;
        let (sin_phi, cos_phi) = Float::sin_cos_pi(angle_pi);
        let p_inv = Complex64::new(-sinh_mu * sin_phi, cosh_mu * cos_phi);
        let p = p_inv.recip();

        poles.push(p);
        neg_poles.push(-p);
    }

    let gain = interleaved_real_ratio(&neg_poles, &neg_zeros);
    if !gain.is_finite() || gain <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type II prototype gain is non-finite".into(),
        });
    }

    Ok(Zpk { zeros, poles, gain })
}

/// Arithmetic-geometric mean `AGM(a0, b0)` for positive `a0, b0`.
fn agm(a0: f64, b0: f64) -> f64 {
    let mut a = a0;
    let mut b = b0;

    for _ in 0..64 {
        let next_a = f64::midpoint(a, b);
        let next_b = Elementary::sqrt(a * b);

        if (next_a - next_b).abs() <= 1e-15 * next_a {
            return next_a;
        }

        a = next_a;
        b = next_b;
    }

    f64::midpoint(a, b)
}

/// Compute elliptic modulus from nome `q in (0, exp(-pi)]` via rapidly convergent theta series.
fn modulus_from_nome(q: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;

    for m in 0_i32..10 {
        let term_n = Elementary::powi(q, m * (m + 1));
        num += term_n;

        if m >= 1 {
            den += Elementary::powi(q, m * m);
        }

        if term_n <= 1e-20 * num {
            break;
        }
    }

    let ratio = num / (1.0 + 2.0 * den);

    4.0 * Elementary::sqrt(q) * ratio * ratio
}

/// Incomplete elliptic integral of the first kind `F(phi, k)` given complementary modulus `kp = sqrt(1 - k^2)`.
fn elliptic_inc_f(phi: f64, kp: f64) -> f64 {
    if phi == 0.0 {
        return 0.0;
    }

    if kp <= 0.0 {
        return Elementary::asinh(Elementary::tan(phi));
    }

    let mut a = 1.0;
    let mut b = kp;
    let mut angle = phi;
    let mut scale = 1.0;

    for _ in 0..64 {
        let mut cycles = Float::floor(angle / PI);
        let mut rem = angle - cycles * PI;

        if rem < 0.0 {
            rem += PI;
            cycles -= 1.0;
        } else if rem >= PI {
            rem -= PI;
            cycles += 1.0;
        }

        let (s, c) = Elementary::sin_cos(rem);
        let delta = Float::atan2(b * s, a * c);
        angle = angle + cycles * PI + delta;

        let next_a = f64::midpoint(a, b);
        let next_b = Elementary::sqrt(a * b);
        scale *= 0.5;

        if (next_a - next_b).abs() <= 1e-15 * next_a {
            return angle * scale / next_a;
        }

        a = next_a;
        b = next_b;
    }

    angle * scale / a
}

/// Real Jacobi elliptic functions `(sn, cn, dn)` at `(u, k)` given both `k` and `kp = sqrt(1 - k^2)`.
fn jacobi_sn_cn_dn(u: f64, k: f64, kp: f64) -> (f64, f64, f64) {
    if u == 0.0 {
        return (0.0, 1.0, 1.0);
    }

    if k <= 0.0 {
        let (s, c) = Elementary::sin_cos(u);
        return (s, c, 1.0);
    }

    if kp <= 0.0 {
        let th = Elementary::tanh(u);
        let sech = 1.0 / Elementary::cosh(u);
        return (th, sech, sech);
    }

    let mut a_seq = [0.0_f64; 32];
    let mut c_seq = [0.0_f64; 32];

    let mut a = 1.0;
    let mut b = kp;
    let mut c = k;
    let mut steps = 0_usize;

    a_seq[0] = a;
    c_seq[0] = c;

    for m in 1..32 {
        let next_a = f64::midpoint(a, b);
        let next_b = Elementary::sqrt(a * b);
        let next_c = (c * c) / (4.0 * next_a);

        a_seq[m] = next_a;
        c_seq[m] = next_c;
        steps = m;

        if next_c <= 1e-16 * next_a {
            break;
        }

        a = next_a;
        b = next_b;
        c = next_c;
    }

    let pow2 = Elementary::powi(2.0, steps as i32);
    let mut phi = pow2 * a_seq[steps] * u;

    for m in (1..=steps).rev() {
        let arg = ((c_seq[m] / a_seq[m]) * Elementary::sin(phi)).clamp(-1.0, 1.0);
        phi = f64::midpoint(phi, Elementary::asin(arg));
    }

    let (sn, cn) = Elementary::sin_cos(phi);
    let dn = Elementary::sqrt(kp * kp + (k * cn) * (k * cn));

    (sn, cn, dn)
}

fn elliptic_prototype(
    order: usize,
    ripple_db: f64,
    stop_atten_db: f64,
) -> Result<Zpk, SpectralError> {
    let eps_p_sq = Elementary::exp_m1(0.1 * ripple_db * LN_10);
    let eps_s_sq = Elementary::exp_m1(0.1 * stop_atten_db * LN_10);

    if !eps_p_sq.is_finite() || !eps_s_sq.is_finite() || eps_p_sq <= 0.0 || eps_s_sq <= eps_p_sq {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic filter ripple/attenuation parameters exceed f64 range".into(),
        });
    }

    let eps_p = Elementary::sqrt(eps_p_sq);
    let eps_s = Elementary::sqrt(eps_s_sq);

    if order == 1 {
        let pole = -1.0 / eps_p;

        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(pole, 0.0)],
            gain: -pole,
        });
    }

    let k1 = eps_p / eps_s;
    let diff_sq = (1.0 + eps_p_sq) * Elementary::exp_m1(0.1 * (stop_atten_db - ripple_db) * LN_10);
    let k1p = Elementary::sqrt((diff_sq / eps_s_sq).clamp(0.0, 1.0));

    if k1 <= 0.0 || k1p <= 0.0 || !k1.is_finite() || !k1p.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic filter discrimination factor underflowed f64".into(),
        });
    }

    let agm_k1 = agm(1.0, k1);
    let agm_k1p = agm(1.0, k1p);
    let k1_prime_complete = 0.5 * PI / agm_k1;

    // Degree equation: K(k) / K'(k) = order * K(k1) / K'(k1) = order * agm(1, k1) / agm(1, k1').
    let ratio = (order as f64) * agm_k1 / agm_k1p;

    let (k, kp) = if ratio <= 1.0 {
        let q = Elementary::exp(-PI / ratio);
        let k_val = modulus_from_nome(q).clamp(0.0, 1.0);
        let kp_val = Elementary::sqrt(((1.0 - k_val) * (1.0 + k_val)).max(0.0));
        (k_val, kp_val)
    } else {
        let qp = Elementary::exp(-PI * ratio);
        let kp_val = modulus_from_nome(qp).clamp(0.0, 1.0);
        let k_val = Elementary::sqrt(((1.0 - kp_val) * (1.0 + kp_val)).max(0.0));
        (k_val, kp_val)
    };

    if k <= 1e-150 || kp <= 1e-150 || !k.is_finite() || !kp.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic filter selectivity exceeds f64 precision".into(),
        });
    }

    let k_complete = 0.5 * PI / agm(1.0, kp);
    let kp_complete = 0.5 * PI / agm(1.0, k);

    // Solve sc(y, k1') = 1 / eps_p  <=>  y = F(atan(1 / eps_p), k1'),
    // then map to w0 = y * K'(k) / K'(k1).
    let phi0 = Elementary::atan(1.0 / eps_p);
    let y = elliptic_inc_f(phi0, k1);
    let w0 = y * (kp_complete / k1_prime_complete);

    let (sb, cb, db) = jacobi_sn_cn_dn(w0, kp, k);
    let k_sq = k * k;
    let kp_sq = kp * kp;

    let half = order / 2;
    let mut zeros = Vec::with_capacity(2 * half);
    let mut neg_zeros = Vec::with_capacity(2 * half);
    let mut poles = Vec::with_capacity(order);
    let mut neg_poles = Vec::with_capacity(order);

    for i in 0..half {
        let u = ((2 * i + 1) as f64) / (order as f64);
        let (sa, ca, da) = jacobi_sn_cn_dn(u * k_complete, k, kp);

        let zeta = ca / da;
        let z_imag = 1.0 / (k * zeta);
        let z_pos = Complex64::new(0.0, z_imag);
        let z_neg = Complex64::new(0.0, -z_imag);

        zeros.push(z_pos);
        zeros.push(z_neg);
        neg_zeros.push(-z_pos);
        neg_zeros.push(-z_neg);

        let denom = kp_sq * cb * cb + k_sq * ca * ca;
        let p_re = -(kp_sq * sa * sb * cb) / denom;
        let p_im = (ca * da * db) / denom;
        let p_pos = Complex64::new(p_re, p_im);
        let p_neg = Complex64::new(p_re, -p_im);

        poles.push(p_pos);
        poles.push(p_neg);
        neg_poles.push(-p_pos);
        neg_poles.push(-p_neg);
    }

    if !order.is_multiple_of(2) {
        let p0 = Complex64::new(-sb / cb, 0.0);
        poles.push(p0);
        neg_poles.push(-p0);
    }

    let dc_gain = if order.is_multiple_of(2) {
        1.0 / Elementary::sqrt(1.0 + eps_p_sq)
    } else {
        1.0
    };
    let gain = dc_gain * interleaved_real_ratio(&neg_poles, &neg_zeros);

    if !gain.is_finite() || gain <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic prototype synthesis produced a non-finite gain".into(),
        });
    }

    Ok(Zpk { zeros, poles, gain })
}

fn bessel_prototype(order: usize) -> Result<Zpk, SpectralError> {
    if order == 1 {
        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(-1.0, 0.0)],
            gain: 1.0,
        });
    }

    if order == 2 {
        let re = -0.5 * Elementary::sqrt(3.0);

        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(re, 0.5), Complex64::new(re, -0.5)],
            gain: 1.0,
        });
    }

    // Build phase-normalized monic reverse Bessel polynomial:
    //   theta_N(s) = sum_{k=0}^N a_k s^k,  a_k = (2N - k)! / (2^(N - k) k! (N - k)!)
    // Rescaled via s = a_0^(1/N) * s_tilde so both leading and constant terms equal 1.
    let mut ln_a = vec![0.0_f64; order + 1];

    for k in (1..=order).rev() {
        let num = ((2 * order - k + 1) * k) as f64;
        let den = (2 * (order - k + 1)) as f64;
        ln_a[k - 1] = ln_a[k] + Elementary::ln(num) - Elementary::ln(den);
    }

    let ln_alpha = ln_a[0] / (order as f64);
    let mut coeffs = vec![0.0_f64; order + 1];

    for k in 0..=order {
        let c = Elementary::exp(ln_a[k] - ((order - k) as f64) * ln_alpha);
        if !c.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: format!("Bessel filter order {order} exceeds f64 coefficient range"),
            });
        }
        coeffs[k] = c;
    }

    coeffs[0] = 1.0;
    coeffs[order] = 1.0;

    // Initialize Aberth–Ehrlich roots on the LHP Butterworth semicircle.
    let mut roots = Vec::with_capacity(order);
    let denom = (2 * order) as f64;

    for m in 0..order {
        let angle_pi = ((2 * m + order + 1) as f64) / denom;
        let (s, c) = Float::sin_cos_pi(angle_pi);
        roots.push(Complex64::new(c, s));
    }

    for _ in 0..250 {
        let mut max_step = 0.0_f64;

        for i in 0..order {
            let z = roots[i];
            let mut p_val = Complex64::new(coeffs[order], 0.0);
            let mut dp_val = Complex64::ZERO;

            for k in (0..order).rev() {
                dp_val = dp_val * z + p_val;
                p_val = p_val * z + Complex64::new(coeffs[k], 0.0);
            }

            if p_val.norm() == 0.0 {
                continue;
            }

            let newton = p_val / dp_val;
            let mut repulsion = Complex64::ZERO;

            for (j, &rj) in roots.iter().enumerate() {
                if j != i {
                    let diff = z - rj;
                    if diff.norm_sqr() > 0.0 {
                        repulsion += diff.recip();
                    }
                }
            }

            let step = newton / (Complex64::ONE - newton * repulsion);
            if !step.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: format!("Bessel polynomial root-finding diverged at order {order}"),
                });
            }

            roots[i] = z - step;
            let rel = step.norm() / roots[i].norm().max(1.0);
            if rel > max_step {
                max_step = rel;
            }
        }

        if max_step <= 1e-15 {
            break;
        }
    }

    // Polish any real root (odd order) and verify strict LHP stability.
    let mut neg_poles = Vec::with_capacity(order);

    for r in &mut roots {
        if r.im.abs() <= 1e-11 * r.norm().max(1.0) {
            let mut x = r.re;

            for _ in 0..6 {
                let mut pv = coeffs[order];
                let mut dpv = 0.0;

                for k in (0..order).rev() {
                    dpv = dpv * x + pv;
                    pv = pv * x + coeffs[k];
                }

                if dpv.abs() > 0.0 {
                    x -= pv / dpv;
                }
            }

            *r = Complex64::new(x, 0.0);
        }

        if !r.is_finite() || r.re >= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("Bessel root-finding failed to stabilize at order {order}"),
            });
        }

        neg_poles.push(-*r);
    }

    let gain = interleaved_real_ratio(&neg_poles, &[]);

    Ok(Zpk {
        zeros: Vec::new(),
        poles: roots,
        gain,
    })
}

/// Stable roots of `s^2 - 2 * half_b * s + wo_sq = 0`.
fn solve_band_quadratic(half_b: Complex64, wo_sq: f64) -> (Complex64, Complex64) {
    let disc = (half_b * half_b - wo_sq).sqrt();

    if half_b.norm_sqr() == 0.0 {
        let wo = Elementary::sqrt(wo_sq);
        return (Complex64::new(0.0, wo), Complex64::new(0.0, -wo));
    }

    let dot = half_b.re * disc.re + half_b.im * disc.im;
    let signed_disc = if dot >= 0.0 { disc } else { -disc };
    let s1 = half_b + signed_disc;
    let s2 = Complex64::new(wo_sq, 0.0) / s1;

    (s1, s2)
}

fn transform_analog_band(
    proto: Zpk,
    band: FilterBand,
    sample_rate_hz: f64,
) -> Result<Zpk, SpectralError> {
    let deg = proto.poles.len().saturating_sub(proto.zeros.len());

    match band {
        FilterBand::Lowpass(fc) => {
            let wo = Float::tan_pi(fc / sample_rate_hz);
            let zeros = proto.zeros.into_iter().map(|z| z * wo).collect();
            let poles = proto.poles.into_iter().map(|p| p * wo).collect();
            let gain = proto.gain * Elementary::powi(wo, deg as i32);

            Ok(Zpk { zeros, poles, gain })
        }
        FilterBand::Highpass(fc) => {
            let wo = Float::tan_pi(fc / sample_rate_hz);
            let neg_z: Vec<Complex64> = proto.zeros.iter().map(|&z| -z).collect();
            let neg_p: Vec<Complex64> = proto.poles.iter().map(|&p| -p).collect();

            let mut zeros = Vec::with_capacity(proto.poles.len());
            for &z in &proto.zeros {
                zeros.push(Complex64::new(wo, 0.0) / z);
            }
            for _ in 0..deg {
                zeros.push(Complex64::ZERO);
            }

            let poles = proto
                .poles
                .iter()
                .map(|&p| Complex64::new(wo, 0.0) / p)
                .collect();
            let gain = proto.gain * interleaved_real_ratio(&neg_z, &neg_p);

            Ok(Zpk { zeros, poles, gain })
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            let w1 = Float::tan_pi(low_hz / sample_rate_hz);
            let w2 = Float::tan_pi(high_hz / sample_rate_hz);
            let bw = w2 - w1;
            let wo_sq = w1 * w2;

            let mut zeros = Vec::with_capacity(2 * proto.zeros.len() + deg);
            for &z in &proto.zeros {
                let (s1, s2) = solve_band_quadratic(z * (0.5 * bw), wo_sq);
                zeros.push(s1);
                zeros.push(s2);
            }
            for _ in 0..deg {
                zeros.push(Complex64::ZERO);
            }

            let mut poles = Vec::with_capacity(2 * proto.poles.len());
            for &p in &proto.poles {
                let (s1, s2) = solve_band_quadratic(p * (0.5 * bw), wo_sq);
                poles.push(s1);
                poles.push(s2);
            }

            let gain = proto.gain * Elementary::powi(bw, deg as i32);

            Ok(Zpk { zeros, poles, gain })
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let w1 = Float::tan_pi(low_hz / sample_rate_hz);
            let w2 = Float::tan_pi(high_hz / sample_rate_hz);
            let bw = w2 - w1;
            let wo_sq = w1 * w2;
            let wo = Elementary::sqrt(wo_sq);

            let neg_z: Vec<Complex64> = proto.zeros.iter().map(|&z| -z).collect();
            let neg_p: Vec<Complex64> = proto.poles.iter().map(|&p| -p).collect();

            let mut zeros = Vec::with_capacity(2 * proto.poles.len());
            for &z in &proto.zeros {
                let half_b = Complex64::new(0.5 * bw, 0.0) / z;
                let (s1, s2) = solve_band_quadratic(half_b, wo_sq);
                zeros.push(s1);
                zeros.push(s2);
            }
            for _ in 0..deg {
                zeros.push(Complex64::new(0.0, wo));
                zeros.push(Complex64::new(0.0, -wo));
            }

            let mut poles = Vec::with_capacity(2 * proto.poles.len());
            for &p in &proto.poles {
                let half_b = Complex64::new(0.5 * bw, 0.0) / p;
                let (s1, s2) = solve_band_quadratic(half_b, wo_sq);
                poles.push(s1);
                poles.push(s2);
            }

            let gain = proto.gain * interleaved_real_ratio(&neg_z, &neg_p);

            Ok(Zpk { zeros, poles, gain })
        }
    }
}

/// Bilinear mapping `s = (z - 1) / (z + 1)  <=>  z = (1 + s) / (1 - s)`.
fn bilinear_zpk(analog: Zpk) -> Result<Zpk, SpectralError> {
    let deg = analog.poles.len().saturating_sub(analog.zeros.len());

    let mut num_factors = Vec::with_capacity(analog.zeros.len());
    let mut den_factors = Vec::with_capacity(analog.poles.len());
    let mut zeros = Vec::with_capacity(analog.poles.len());
    let mut poles = Vec::with_capacity(analog.poles.len());

    for &z in &analog.zeros {
        let one_minus_z = Complex64::ONE - z;
        num_factors.push(one_minus_z);
        zeros.push((Complex64::ONE + z) / one_minus_z);
    }

    for _ in 0..deg {
        zeros.push(Complex64::new(-1.0, 0.0));
    }

    for &p in &analog.poles {
        let one_minus_p = Complex64::ONE - p;
        den_factors.push(one_minus_p);
        poles.push((Complex64::ONE + p) / one_minus_p);
    }

    let gain = analog.gain * interleaved_real_ratio(&num_factors, &den_factors);

    if !gain.is_finite()
        || zeros.iter().any(|z| !z.is_finite())
        || poles.iter().any(|p| !p.is_finite())
    {
        return Err(SpectralError::InvalidParameter {
            message: "bilinear transform produced non-finite zeros, poles, or gain".into(),
        });
    }

    Ok(Zpk { zeros, poles, gain })
}

/// Partition a conjugate-symmetric multiset of roots into real values and upper-half-plane
/// complex conjugate representatives, guaranteeing `reals.len() + 2 * pairs.len() == roots.len()`.
fn split_real_and_pairs(roots: &[Complex64]) -> (Vec<f64>, Vec<Complex64>) {
    let mut used = vec![false; roots.len()];
    let mut pairs = Vec::new();
    let mut reals = Vec::new();

    // Match largest-|im| complex roots with their closest conjugate partner first.
    let mut order: Vec<usize> = (0..roots.len()).collect();
    order.sort_by(|&i, &j| {
        roots[j]
            .im
            .abs()
            .total_cmp(&roots[i].im.abs())
            .then_with(|| roots[i].re.total_cmp(&roots[j].re))
    });

    for &i in &order {
        if used[i] {
            continue;
        }

        let r = roots[i];
        let tol = 1e-10 * r.norm().max(1.0);

        if r.im.abs() <= tol {
            used[i] = true;
            reals.push(r.re);
            continue;
        }

        let target = r.conj();
        let mut best_j = None;
        let mut best_dist = f64::INFINITY;

        for (j, &cand) in roots.iter().enumerate() {
            if j == i || used[j] {
                continue;
            }

            let dist = (cand - target).norm();
            if dist < best_dist {
                best_dist = dist;
                best_j = Some(j);
            }
        }

        if let Some(j) = best_j
            && best_dist <= 1e-5 * r.norm().max(1.0)
        {
            let partner = roots[j];
            used[i] = true;
            used[j] = true;
            pairs.push(Complex64::new(
                f64::midpoint(r.re, partner.re),
                f64::midpoint(r.im.abs(), partner.im.abs()),
            ));
        } else {
            used[i] = true;
            reals.push(r.re);
        }
    }

    (reals, pairs)
}

fn pop_closest_real(reals: &mut Vec<f64>, target: Complex64) -> f64 {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;

    for (i, &r) in reals.iter().enumerate() {
        let dist = (Complex64::new(r, 0.0) - target).norm_sqr();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }

    reals.swap_remove(best_idx)
}

fn pop_closest_pair(pairs: &mut Vec<Complex64>, target: Complex64) -> Complex64 {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;

    for (i, &z) in pairs.iter().enumerate() {
        let dist = (z - target).norm_sqr();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }

    pairs.swap_remove(best_idx)
}

fn pair_zeros_for_pole(
    pole: Complex64,
    z_reals: &mut Vec<f64>,
    z_pairs: &mut Vec<Complex64>,
) -> (f64, f64) {
    let min_real_dist = z_reals
        .iter()
        .map(|&r| (Complex64::new(r, 0.0) - pole).norm())
        .fold(f64::INFINITY, f64::min);

    let min_pair_dist = z_pairs
        .iter()
        .map(|&z| (z - pole).norm())
        .fold(f64::INFINITY, f64::min);

    let use_pair = !z_pairs.is_empty() && (z_reals.len() < 2 || min_pair_dist <= min_real_dist);

    if use_pair {
        let z = pop_closest_pair(z_pairs, pole);
        (-2.0 * z.re, z.norm_sqr())
    } else {
        let z1 = pop_closest_real(z_reals, pole);
        let z2 = pop_closest_real(z_reals, pole);
        (-(z1 + z2), z1 * z2)
    }
}

/// Convert digital ZPK to cascaded normalized SOS sections using nearest pole-zero pairing,
/// ordered from lowest-Q (first) to highest-Q (last).
fn zpk2sos(zpk: &Zpk) -> Result<Vec<SosSection<f64>>, SpectralError> {
    let n_poles = zpk.poles.len();
    if n_poles == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "zpk2sos requires at least one pole".into(),
        });
    }

    let (mut z_reals, mut z_pairs) = split_real_and_pairs(&zpk.zeros);
    let (mut p_reals, mut p_pairs) = split_real_and_pairs(&zpk.poles);

    while z_reals.len() + 2 * z_pairs.len() < n_poles {
        z_reals.push(0.0);
    }

    let n_sections = n_poles.div_ceil(2);
    let mut sections = vec![
        SosSection {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
        n_sections
    ];

    let start_sec = if !n_poles.is_multiple_of(2) {
        if p_reals.is_empty() || z_reals.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "odd-order digital filter lacks matching real pole/zero".into(),
            });
        }

        // Place the real pole farthest from the unit circle in section 0 as a 1st-order stage.
        let mut far_idx = 0;
        let mut far_dist = -1.0_f64;

        for (i, &p) in p_reals.iter().enumerate() {
            let d = (1.0 - p.abs()).abs();
            if d > far_dist {
                far_dist = d;
                far_idx = i;
            }
        }

        let p0 = p_reals.swap_remove(far_idx);
        let z0 = pop_closest_real(&mut z_reals, Complex64::new(p0, 0.0));

        sections[0] = SosSection {
            b0: 1.0,
            b1: -z0,
            b2: 0.0,
            a1: -p0,
            a2: 0.0,
        };

        1
    } else {
        0
    };

    // Fill sections from highest index (closest to unit circle / highest Q) down to start_sec.
    for sec in (start_sec..n_sections).rev() {
        let best_pair = p_pairs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, (1.0 - p.norm()).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1));

        let best_real = p_reals
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, (1.0 - p.abs()).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1));

        let pick_complex = match (best_pair, best_real) {
            (Some((_, dp)), Some((_, dr))) => dp <= dr,
            (Some(_), None) => true,
            _ => false,
        };

        if pick_complex {
            let idx = best_pair.map_or(0, |(i, _)| i);
            let p = p_pairs.swap_remove(idx);
            let (b1, b2) = pair_zeros_for_pole(p, &mut z_reals, &mut z_pairs);

            sections[sec] = SosSection {
                b0: 1.0,
                b1,
                b2,
                a1: -2.0 * p.re,
                a2: p.norm_sqr(),
            };
        } else {
            let idx1 = best_real.map_or(0, |(i, _)| i);
            let p1 = p_reals.swap_remove(idx1);

            let idx2 = p_reals
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (1.0 - a.abs()).abs().total_cmp(&(1.0 - b.abs()).abs()))
                .map_or(0, |(i, _)| i);
            let p2 = p_reals.swap_remove(idx2);

            let (b1, b2) = if z_reals.len() >= 2 && z_pairs.is_empty() {
                let z1 = pop_closest_real(&mut z_reals, Complex64::new(p1, 0.0));
                let z2 = pop_closest_real(&mut z_reals, Complex64::new(p2, 0.0));
                (-(z1 + z2), z1 * z2)
            } else {
                pair_zeros_for_pole(
                    Complex64::new(f64::midpoint(p1, p2), 0.0),
                    &mut z_reals,
                    &mut z_pairs,
                )
            };

            sections[sec] = SosSection {
                b0: 1.0,
                b1,
                b2,
                a1: -(p1 + p2),
                a2: p1 * p2,
            };
        }
    }

    sections[0].b0 *= zpk.gain;
    sections[0].b1 *= zpk.gain;
    sections[0].b2 *= zpk.gain;

    Ok(sections)
}

// ============================================================================
// Parks–McClellan (Remez Exchange) Equiripple Linear-Phase FIR Filter Design
// ============================================================================

/// Frequency-band specification for Parks–McClellan equiripple FIR synthesis via [`remez_fir`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezBand {
    /// Lower band edge in Hz (`0 <= low_hz <= high_hz <= sample_rate_hz / 2`).
    pub low_hz: f64,
    /// Upper band edge in Hz (`low_hz <= high_hz <= sample_rate_hz / 2`).
    pub high_hz: f64,
    /// Target zero-phase amplitude response across this band.
    pub desired: f64,
    /// Positive relative error weight for this band (`> 0`).
    pub weight: f64,
}

/// Design a linear-phase symmetric equiripple FIR filter of length `num_taps` using the
/// Parks–McClellan (Remez exchange) algorithm.
///
/// Supports both odd `num_taps` (Type-I symmetric) and even `num_taps` (Type-II symmetric)
/// impulse responses, guaranteeing exact symmetry `h[k] == h[num_taps - 1 - k]`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `num_taps == 0`, `bands` is empty,
/// `sample_rate_hz` is non-positive or non-finite, any band has non-finite fields, non-positive
/// weight, inverted edges, out-of-range edges outside `[0, sample_rate_hz / 2]`, overlapping or
/// touching bands, or insufficient distinct frequency points to determine the minimax polynomial.
pub fn remez_fir<F: Float>(
    num_taps: usize,
    bands: &[RemezBand],
    sample_rate_hz: f64,
) -> Result<Vec<F>, SpectralError> {
    const GRID_DENSITY: usize = 16;
    const MAX_ITERS: usize = 64;

    if num_taps == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "remez_fir requires num_taps >= 1".into(),
        });
    }

    if bands.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "remez_fir requires at least one frequency band".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    let nyq = 0.5 * sample_rate_hz;
    let is_even = num_taps.is_multiple_of(2);

    for (i, b) in bands.iter().enumerate() {
        if !b.low_hz.is_finite()
            || !b.high_hz.is_finite()
            || !b.desired.is_finite()
            || !b.weight.is_finite()
        {
            return Err(SpectralError::InvalidParameter {
                message: format!("Remez band {i} contains non-finite values"),
            });
        }

        if b.weight <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("Remez band {i} weight must be positive"),
            });
        }

        if b.low_hz < 0.0 || b.low_hz > b.high_hz || b.high_hz > nyq {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Remez band {i} edges [{}, {}] must satisfy 0 <= low_hz <= high_hz <= {nyq}",
                    b.low_hz, b.high_hz
                ),
            });
        }

        if i > 0 && b.low_hz <= bands[i - 1].high_hz {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Remez bands must be strictly increasing and separated (band {i} overlaps or touches band {})",
                    i - 1
                ),
            });
        }

        if is_even && (b.low_hz / sample_rate_hz) >= 0.5 - 1e-12 {
            return Err(SpectralError::InvalidParameter {
                message:
                    "even-length (Type-II) symmetric FIR cannot place a band exclusively at Nyquist"
                        .into(),
            });
        }
    }

    let num_basis = num_taps.div_ceil(2);
    let num_ext = num_basis + 1;

    // Build dense frequency grid with adaptive refinement for narrow bands.
    let total_width: f64 = bands
        .iter()
        .map(|b| (b.high_hz - b.low_hz) / sample_rate_hz)
        .sum();
    let base_df = 0.5 / ((GRID_DENSITY * num_basis) as f64);
    let df = if total_width > 0.0 {
        base_df.min(total_width / ((8 * num_ext) as f64))
    } else {
        base_df
    };

    let mut grid_f = Vec::new();
    let mut grid_x = Vec::new();
    let mut grid_d = Vec::new();
    let mut grid_w = Vec::new();
    let mut band_ranges: Vec<(usize, usize)> = Vec::with_capacity(bands.len());

    for b in bands {
        let f_lo = b.low_hz / sample_rate_hz;
        let mut f_hi = b.high_hz / sample_rate_hz;

        if is_even && f_hi >= 0.5 - 1e-12 {
            f_hi = (0.5 - 0.5 * df).max(f_lo);
        }

        let start = grid_f.len();
        let width = f_hi - f_lo;

        let n_pts = if width <= 1e-15 {
            1
        } else {
            (Float::round(width / df) as usize).max(2)
        };

        for j in 0..n_pts {
            let f = if n_pts == 1 {
                f_lo
            } else {
                f_lo + width * (j as f64) / ((n_pts - 1) as f64)
            };

            let q = if is_even { Float::cos_pi(f) } else { 1.0 };

            grid_f.push(f);
            grid_x.push(Float::cos_pi(2.0 * f));
            grid_d.push(b.desired / q);
            grid_w.push(b.weight * q);
        }

        band_ranges.push((start, grid_f.len()));
    }

    let grid_len = grid_f.len();
    if grid_len < num_ext {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "dense grid has only {grid_len} frequency points; need at least {num_ext}"
            ),
        });
    }

    // Initialize extremal indices uniformly across the dense grid.
    let mut ext: Vec<usize> = (0..num_ext)
        .map(|k| k * (grid_len - 1) / num_basis)
        .collect();
    let mut prev_ext = vec![usize::MAX; num_ext];
    let mut best_ext = ext.clone();
    let mut best_spread = f64::INFINITY;

    let mut nodes_x = vec![0.0_f64; num_ext];
    let mut bary_w = vec![0.0_f64; num_ext];
    let mut values_y = vec![0.0_f64; num_ext];
    let mut errors = vec![0.0_f64; grid_len];

    for _ in 0..MAX_ITERS {
        let delta = solve_remez_interpolation(
            &ext,
            &grid_x,
            &grid_d,
            &grid_w,
            &mut nodes_x,
            &mut bary_w,
            &mut values_y,
        );

        let mut ext_cursor = 0_usize;
        let mut max_err = 0.0_f64;

        for i in 0..grid_len {
            let err = if ext_cursor < num_ext && i == ext[ext_cursor] {
                let sign = if ext_cursor.is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                ext_cursor += 1;
                sign * delta
            } else {
                let p_val = barycentric_eval(grid_x[i], &nodes_x, &bary_w, &values_y);
                grid_w[i] * (grid_d[i] - p_val)
            };

            errors[i] = err;
            let ae = err.abs();
            if ae > max_err {
                max_err = ae;
            }
        }

        let abs_delta = delta.abs();
        let spread = if max_err > 1e-15 {
            (max_err - abs_delta) / max_err
        } else {
            0.0
        };

        if spread < best_spread {
            best_spread = spread;
            best_ext.clone_from(&ext);
        }

        if max_err <= 1e-13 || spread <= 1e-10 {
            break;
        }

        let next_ext = exchange_extrema(&errors, &band_ranges, &ext, num_ext);

        if next_ext == ext || next_ext == prev_ext {
            break;
        }

        prev_ext.clone_from(&ext);
        ext = next_ext;
    }

    // Recompute final barycentric interpolant on the converged/best extremal set.
    solve_remez_interpolation(
        &best_ext,
        &grid_x,
        &grid_d,
        &grid_w,
        &mut nodes_x,
        &mut bary_w,
        &mut values_y,
    );

    // Sample the converged zero-phase amplitude response and invert exactly via real IDFT.
    let mut amp = Vec::with_capacity(num_basis);
    let n_f64 = num_taps as f64;

    for m in 0..num_basis {
        let f_m = (m as f64) / n_f64;
        let x_m = Float::cos_pi(2.0 * f_m);
        let q_m = if is_even { Float::cos_pi(f_m) } else { 1.0 };
        amp.push(q_m * barycentric_eval(x_m, &nodes_x, &bary_w, &values_y));
    }

    let mut taps = vec![F::ZERO; num_taps];

    if is_even {
        let half = num_taps / 2;

        for n in 0..half {
            let mut sum = amp[0];
            let shift = (n as f64) + 0.5;

            for (m, &am) in amp.iter().enumerate().skip(1) {
                sum += 2.0 * am * Float::cos_pi(2.0 * (m as f64) * shift / n_f64);
            }

            let val = F::from_f64(sum / n_f64);
            taps[half - 1 - n] = val;
            taps[half + n] = val;
        }
    } else {
        let mid = num_taps / 2;

        for n in 0..=mid {
            let mut sum = amp[0];

            for (m, &am) in amp.iter().enumerate().skip(1) {
                sum += 2.0 * am * Float::cos_pi(2.0 * (m as f64) * (n as f64) / n_f64);
            }

            let val = F::from_f64(sum / n_f64);
            taps[mid - n] = val;
            taps[mid + n] = val;
        }
    }

    Ok(taps)
}

/// Compute overflow-free barycentric weights, analytic equiripple deviation `delta`,
/// and extremal target values `y_k = D_k - (-1)^k * delta / W_k`.
fn solve_remez_interpolation(
    ext: &[usize],
    grid_x: &[f64],
    grid_d: &[f64],
    grid_w: &[f64],
    nodes_x: &mut [f64],
    bary_w: &mut [f64],
    values_y: &mut [f64],
) -> f64 {
    let m = ext.len();

    for (k, &idx) in ext.iter().enumerate() {
        nodes_x[k] = grid_x[idx];
    }

    // Log-domain barycentric weights keep max(|b_k|) == 1.0 even for very long FIR filters.
    let mut log_abs = vec![0.0_f64; m];
    let mut max_log = f64::NEG_INFINITY;

    for k in 0..m {
        let xk = nodes_x[k];
        let mut acc = 0.0_f64;

        for (j, &xj) in nodes_x.iter().enumerate() {
            if j != k {
                acc -= Elementary::ln((xk - xj).abs().max(1e-300));
            }
        }

        log_abs[k] = acc;
        if acc > max_log {
            max_log = acc;
        }
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for k in 0..m {
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mag = Elementary::exp(log_abs[k] - max_log);
        let bk = sign * mag;

        bary_w[k] = bk;

        let idx = ext[k];
        num += bk * grid_d[idx];
        den += mag / grid_w[idx];
    }

    let delta = num / den;

    for k in 0..m {
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let idx = ext[k];
        values_y[k] = grid_d[idx] - sign * delta / grid_w[idx];
    }

    delta
}

#[inline]
fn barycentric_eval(x: f64, nodes_x: &[f64], bary_w: &[f64], values_y: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for ((&xk, &bk), &yk) in nodes_x.iter().zip(bary_w.iter()).zip(values_y.iter()) {
        let diff = x - xk;
        if diff.abs() <= 1e-14 {
            return yk;
        }

        let term = bk / diff;
        num += term * yk;
        den += term;
    }

    num / den
}

/// Multi-extremum Remez exchange step returning exactly `num_ext` sorted grid indices.
fn exchange_extrema(
    errors: &[f64],
    band_ranges: &[(usize, usize)],
    current_ext: &[usize],
    num_ext: usize,
) -> Vec<usize> {
    let mut candidates = Vec::new();

    for &(start, end) in band_ranges {
        let len = end - start;
        if len == 0 {
            continue;
        }

        if len == 1 {
            if errors[start] != 0.0 {
                candidates.push(start);
            }
            continue;
        }

        let e0 = errors[start];
        let e1 = errors[start + 1];
        if (e0 > 0.0 && e0 >= e1) || (e0 < 0.0 && e0 <= e1) {
            candidates.push(start);
        }

        for i in (start + 1)..(end - 1) {
            let prev = errors[i - 1];
            let cur = errors[i];
            let next = errors[i + 1];

            let is_pos_peak = cur > 0.0 && cur >= prev && cur > next;
            let is_neg_trough = cur < 0.0 && cur <= prev && cur < next;

            if is_pos_peak || is_neg_trough {
                candidates.push(i);
            }
        }

        let e_last = errors[end - 1];
        let e_prev = errors[end - 2];
        if (e_last > 0.0 && e_last >= e_prev) || (e_last < 0.0 && e_last <= e_prev) {
            candidates.push(end - 1);
        }
    }

    // Enforce strict sign alternation, keeping the largest |E| within same-sign runs.
    let mut alt: Vec<usize> = Vec::with_capacity(candidates.len());

    for idx in candidates {
        if let Some(&last) = alt.last() {
            let same_sign = (errors[idx] > 0.0) == (errors[last] > 0.0);
            if !same_sign {
                alt.push(idx);
            } else if errors[idx].abs() > errors[last].abs() {
                let last_pos = alt.len() - 1;
                alt[last_pos] = idx;
            }
        } else {
            alt.push(idx);
        }
    }

    // Fallback: include general local slope-change extrema if strict sign peaks are too few.
    if alt.len() < num_ext {
        let mut general = Vec::new();

        for &(start, end) in band_ranges {
            let len = end - start;
            if len == 1 {
                general.push(start);
                continue;
            }

            general.push(start);

            for i in (start + 1)..(end - 1) {
                let prev = errors[i - 1];
                let cur = errors[i];
                let next = errors[i + 1];

                if (cur >= prev && cur > next) || (cur <= prev && cur < next) {
                    general.push(i);
                }
            }

            general.push(end - 1);
        }

        alt = general;
    }

    // Prune surplus alternating extrema while preserving strict alternation.
    while alt.len() > num_ext {
        let extra = alt.len() - num_ext;
        let first_err = errors[alt[0]].abs();
        let last_err = errors[alt[alt.len() - 1]].abs();

        if extra == 1 {
            if first_err <= last_err {
                alt.remove(0);
            } else {
                alt.pop();
            }
        } else {
            let mut best_pair_idx = 0;
            let mut best_pair_cost = f64::INFINITY;

            for j in 0..(alt.len() - 1) {
                let cost = errors[alt[j]].abs().max(errors[alt[j + 1]].abs());
                if cost < best_pair_cost {
                    best_pair_cost = cost;
                    best_pair_idx = j;
                }
            }

            let min_end = first_err.min(last_err);

            if min_end <= best_pair_cost {
                if first_err <= last_err {
                    alt.remove(0);
                } else {
                    alt.pop();
                }
            } else {
                alt.remove(best_pair_idx + 1);
                alt.remove(best_pair_idx);
            }
        }
    }

    // Final safeguard if degenerate inputs still leave fewer than `num_ext` points.
    if alt.len() < num_ext {
        let mut pool: Vec<usize> = (0..errors.len()).collect();
        pool.sort_by(|&a, &b| errors[b].abs().total_cmp(&errors[a].abs()));

        for &idx in current_ext {
            if alt.len() >= num_ext {
                break;
            }
            if !alt.contains(&idx) {
                alt.push(idx);
            }
        }

        for idx in pool {
            if alt.len() >= num_ext {
                break;
            }
            if !alt.contains(&idx) {
                alt.push(idx);
            }
        }

        alt.sort_unstable();
    }

    alt
}

// ============================================================================
// Polyphase Rational Resampler (up / down)
// ============================================================================

/// Rational `up / down` polyphase FIR resampler using a Kaiser-windowed sinc prototype.
///
/// [`Self::process_into`] performs zero heap allocations and applies constant edge extension so
/// DC signals pass without boundary droop.
#[derive(Clone, Debug, PartialEq)]
pub struct PolyphaseResampler<F> {
    up: usize,
    down: usize,
    half_len: usize,
    taps_per_phase: usize,
    phases: Vec<F>,
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

impl<F> PolyphaseResampler<F> {
    /// Reduced integer upsampling factor `p` (`gcd(up, down) == 1`).
    #[must_use]
    #[inline]
    pub fn up(&self) -> usize {
        self.up
    }

    /// Reduced integer downsampling factor `q` (`gcd(up, down) == 1`).
    #[must_use]
    #[inline]
    pub fn down(&self) -> usize {
        self.down
    }

    /// Output sample count `ceil(input_len * up / down)` for a given `input_len`.
    #[must_use]
    #[inline]
    pub fn output_len(&self, input_len: usize) -> usize {
        input_len.saturating_mul(self.up).div_ceil(self.down)
    }
}

impl<F: Float> PolyphaseResampler<F> {
    /// Construct a polyphase rational resampler for rate ratio `up / down`.
    ///
    /// Reduces `(up, down)` by `gcd(up, down)`, synthesizes a symmetric Kaiser-windowed sinc
    /// low-pass prototype with cutoff `0.5 / max(up, down)` and length
    /// `2 * half_len_per_phase * max(up, down) + 1`, scales by `up`, and splits into `up`
    /// unity-DC-gain polyphase sub-filters.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `up == 0`, `down == 0`,
    /// `half_len_per_phase == 0`, `kaiser_beta` is negative or non-finite, or filter length
    /// overflows `usize`.
    pub fn new(
        up: usize,
        down: usize,
        half_len_per_phase: usize,
        kaiser_beta: f64,
    ) -> Result<Self, SpectralError> {
        if up == 0 || down == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "PolyphaseResampler requires up >= 1 and down >= 1".into(),
            });
        }

        if half_len_per_phase == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "half_len_per_phase must be at least 1".into(),
            });
        }

        if !kaiser_beta.is_finite() || kaiser_beta < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "kaiser_beta must be finite and nonnegative".into(),
            });
        }

        let g = gcd_usize(up, down);
        let up_red = up / g;
        let down_red = down / g;
        let max_rate = up_red.max(down_red);

        let half_len = half_len_per_phase.checked_mul(max_rate).ok_or_else(|| {
            SpectralError::InvalidParameter {
                message: "polyphase prototype half-length overflowed usize".into(),
            }
        })?;

        let num_taps = half_len
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "polyphase prototype length overflowed usize".into(),
            })?;

        let fc = 0.5 / (max_rate as f64);
        let two_fc = 2.0 * fc;
        let half_len_f = half_len as f64;
        let i0e_beta = bessel_i0e(kaiser_beta);

        let mut proto = Vec::with_capacity(num_taps);
        let mut proto_sum = 0.0_f64;

        for k in 0..num_taps {
            let m = (k as isize) - (half_len as isize);
            let m_f = m as f64;

            let sinc_val = if m == 0 {
                two_fc
            } else {
                Float::sin_pi(two_fc * m_f) / (PI * m_f)
            };

            let u = m_f / half_len_f;
            let arg = Elementary::sqrt((1.0 - u * u).max(0.0));
            let win = (bessel_i0e(kaiser_beta * arg) / i0e_beta)
                * Elementary::exp(kaiser_beta * (arg - 1.0));

            let tap = sinc_val * win;
            proto.push(tap);
            proto_sum += tap;
        }

        let gain = (up_red as f64) / proto_sum;
        for tap in &mut proto {
            *tap *= gain;
        }

        let taps_per_phase = num_taps.div_ceil(up_red);
        let mut phases = vec![F::ZERO; up_red * taps_per_phase];

        for p in 0..up_red {
            let mut phase_sum = 0.0_f64;

            for t in 0..taps_per_phase {
                let idx = p + t * up_red;
                if idx < num_taps {
                    phase_sum += proto[idx];
                }
            }

            let inv_phase_sum = if phase_sum.abs() > 1e-15 {
                1.0 / phase_sum
            } else {
                1.0
            };

            let dst_base = p * taps_per_phase;

            for t in 0..taps_per_phase {
                let idx = p + t * up_red;
                let val = if idx < num_taps {
                    proto[idx] * inv_phase_sum
                } else {
                    0.0
                };
                phases[dst_base + t] = F::from_f64(val);
            }
        }

        Ok(Self {
            up: up_red,
            down: down_red,
            half_len,
            taps_per_phase,
            phases,
        })
    }

    /// Resample `input` into `output` with zero heap allocations.
    ///
    /// Uses constant edge extension (`input[0]` on the left, `input[last]` on the right) so DC
    /// levels pass with `< 1e-12` error and bandlimited sinusoids pass cleanly with zero delay.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `input.len() * self.up()` overflows `usize`,
    /// or [`SpectralError::LengthMismatch`] if `output.len() != self.output_len(input.len())`.
    pub fn process_into(&self, input: &[F], output: &mut [F]) -> Result<(), SpectralError> {
        let scaled_len =
            input
                .len()
                .checked_mul(self.up)
                .ok_or_else(|| SpectralError::InvalidParameter {
                    message: "resampler output length overflowed usize".into(),
                })?;
        let expected_out = scaled_len.div_ceil(self.down);

        if output.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            });
        }

        if input.is_empty() {
            return Ok(());
        }

        let n = input.len();
        let taps_len = self.taps_per_phase;
        let mut center = self.half_len;

        for out_slot in output.iter_mut() {
            let phase = center % self.up;
            let base = center / self.up;
            center += self.down;

            let coeff_start = phase * taps_len;
            let coeffs = &self.phases[coeff_start..coeff_start + taps_len];
            let mut acc = 0.0_f64;

            if base + 1 >= taps_len && base < n {
                for (t, &c) in coeffs.iter().enumerate() {
                    acc += c.to_f64() * input[base - t].to_f64();
                }
            } else {
                for (t, &c) in coeffs.iter().enumerate() {
                    let idx = (base as isize) - (t as isize);
                    let sample = if idx < 0 {
                        input[0]
                    } else if (idx as usize) >= n {
                        input[n - 1]
                    } else {
                        input[idx as usize]
                    };

                    acc += c.to_f64() * sample.to_f64();
                }
            }

            *out_slot = F::from_f64(acc);
        }

        Ok(())
    }

    /// Resample `input` and return the result in a newly allocated vector.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if the output length overflows `usize`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, SpectralError> {
        let scaled_len =
            input
                .len()
                .checked_mul(self.up)
                .ok_or_else(|| SpectralError::InvalidParameter {
                    message: "resampler output length overflowed usize".into(),
                })?;
        let out_len = scaled_len.div_ceil(self.down);
        let mut output = vec![F::ZERO; out_len];

        self.process_into(input, &mut output)?;

        Ok(output)
    }
}

/// Resample `signal` by rational factor `up / down` using default polyphase parameters
/// (`half_len_per_phase = 10`, `kaiser_beta = 5.0`), matching `scipy.signal.resample_poly`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `up == 0`, `down == 0`, or the filter or
/// output length overflows `usize`.
pub fn resample_poly<F: Float>(
    signal: &[F],
    up: usize,
    down: usize,
) -> Result<Vec<F>, SpectralError> {
    let resampler = PolyphaseResampler::<F>::new(up, down, 10, 5.0)?;

    resampler.process(signal)
}
