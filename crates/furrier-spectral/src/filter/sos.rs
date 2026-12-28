//! Digital IIR filter specifications, normalized biquad sections, and stateful/zero-phase
//! second-order-section filtering.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::Float;

use crate::SpectralError;

use super::prototypes::{
    bessel_prototype, butterworth_prototype, chebyshev1_prototype, chebyshev2_prototype,
    elliptic_prototype, validate_iir_spec,
};
use super::transform::{bilinear_zpk, transform_analog_band, zpk2sos};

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
