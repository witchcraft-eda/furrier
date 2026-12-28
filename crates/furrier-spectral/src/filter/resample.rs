//! Polyphase rational `up / down` FIR resampling.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_core::{Elementary, Float};

use crate::SpectralError;
use crate::window::bessel_i0e;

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
