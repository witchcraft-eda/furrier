//! Window functions with coherent gain and equivalent noise bandwidth (ENBW).

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use furrier_core::FftPlan;

use crate::SpectralError;

/// Standard spectral analysis window functions.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Window {
    /// Boxcar (unity) window: best frequency resolution, -13 dB sidelobes.
    Rectangular,
    /// Raised-cosine Hann window: -31.5 dB sidelobes, 1.50 bin ENBW.
    Hann,
    /// Hamming window (`0.54 - 0.46 cos`): -42.7 dB sidelobes.
    Hamming,
    /// Classic 3-term Blackman window: -58 dB sidelobes.
    Blackman,
    /// 4-term minimum-sidelobe Blackman–Harris window: -92 dB sidelobes.
    BlackmanHarris4,
    /// 4-term continuous-first-derivative Nuttall window: -98 dB sidelobes.
    Nuttall,
    /// 5-term ISO/Heinzel flat-top window: < 0.01 dB amplitude flatness.
    FlatTop,
    /// Kaiser–Bessel window parameterized by `beta >= 0` (`beta = 0` is rectangular).
    Kaiser(f64),
    /// Tapered-cosine Tukey window parameterized by cosine fraction `alpha in [0, 1]`.
    /// (`alpha = 0` is rectangular; `alpha = 1` is Hann).
    Tukey(f64),
    /// Equiripple Dolph–Chebyshev window parameterized by sidelobe attenuation `atten_db > 0`.
    DolphChebyshev(f64),
}

/// Endpoint symmetry convention for discrete window generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WindowSymmetry {
    /// DFT-even (`denominator = N`): ideal for spectral analysis and periodic FFTs.
    #[default]
    Periodic,
    /// Symmetric (`denominator = N - 1`): ideal for FIR filter design.
    Symmetric,
}

/// Precomputed window samples together with exact normalization statistics.
#[derive(Clone, Debug)]
pub struct WindowCoefficients<F: Float> {
    weights: Vec<F>,
    sum: f64,
    power_sum: f64,
}

/// Error-free two-sum `(s, e)` with `a + b == s + e` exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Evaluate `sum_{k=0}^{...} ((x/2)^2)^k / (k!)^2` in double-double (~106-bit) precision
/// so `bessel_i0` and `bessel_i0e` stay within `<= 1 ULP` all the way to the crossover `x = 25`.
#[inline]
fn i0_power_series_dd(ax: f64) -> (f64, f64) {
    let half_x = 0.5 * ax;
    let y_hi = half_x * half_x;
    let y_lo = half_x.mul_add(half_x, -y_hi);

    let mut t_hi = 1.0_f64;
    let mut t_lo = 0.0_f64;
    let mut s_hi = 1.0_f64;
    let mut s_lo = 0.0_f64;

    for k in 1..=120 {
        let d = (k * k) as f64;
        let p_hi = t_hi * y_hi;
        let p_lo = t_hi.mul_add(y_hi, -p_hi) + t_hi * y_lo + t_lo * y_hi;

        let q_hi = p_hi / d;
        let q_lo = (q_hi.mul_add(-d, p_hi) + p_lo) / d;
        let (nt_hi, nt_lo) = two_sum(q_hi, q_lo);
        t_hi = nt_hi;
        t_lo = nt_lo;

        let (ns_hi, e) = two_sum(s_hi, t_hi);
        let (ns_hi, ns_lo) = two_sum(ns_hi, s_lo + t_lo + e);
        s_hi = ns_hi;
        s_lo = ns_lo;

        if t_hi <= s_hi * 1e-22 {
            break;
        }
    }

    (s_hi, s_lo)
}

/// Evaluate `exp(-ax) * I_0(ax)` via the asymptotic expansion for `ax >= 25.0`
/// in double-double precision (`<= 1 ULP`).
#[inline]
fn i0e_asymptotic_dd(ax: f64) -> (f64, f64) {
    // High/low split of `2 * pi = 6.28318530717958647692528676655900577...`.
    const TAU_HI: f64 = core::f64::consts::TAU;
    const TAU_LO: f64 = 2.449_293_598_294_706_4e-16;

    // Accumulate `A(x) = sum_{k=0}^{...} ((2k-1)!!)^2 / (k! * (8x)^k)` in double-double.
    let mut t_hi = 1.0_f64;
    let mut t_lo = 0.0_f64;
    let mut s_hi = 1.0_f64;
    let mut s_lo = 0.0_f64;

    for k in 1..=28 {
        let odd = (2 * k - 1) as f64;
        let num = odd * odd;
        let p_hi = t_hi * num;
        let p_lo = t_hi.mul_add(num, -p_hi) + t_lo * num;

        // Divide by `8 * k` (exact for k <= 28) then by `ax`.
        let d1 = (8 * k) as f64;
        let r1_hi = p_hi / d1;
        let r1_lo = (r1_hi.mul_add(-d1, p_hi) + p_lo) / d1;

        let q_hi = r1_hi / ax;
        let q_lo = (q_hi.mul_add(-ax, r1_hi) + r1_lo) / ax;
        let (nt_hi, nt_lo) = two_sum(q_hi, q_lo);

        if nt_hi > t_hi {
            break;
        }

        t_hi = nt_hi;
        t_lo = nt_lo;

        let (ns_hi, e) = two_sum(s_hi, t_hi);
        let (ns_hi, ns_lo) = two_sum(ns_hi, s_lo + t_lo + e);
        s_hi = ns_hi;
        s_lo = ns_lo;

        if t_hi <= s_hi * 1e-22 {
            break;
        }
    }

    // Compute `sqrt(2 * pi * ax)` to double-double precision with one Heron refinement.
    let m_hi = TAU_HI * ax;
    let m_lo = TAU_HI.mul_add(ax, -m_hi) + TAU_LO * ax;
    let sq_hi = m_hi.sqrt();
    let sq_rem = sq_hi.mul_add(-sq_hi, m_hi) + m_lo;
    let sq_lo = sq_rem / (2.0 * sq_hi);
    let (den_hi, den_lo) = two_sum(sq_hi, sq_lo);

    // Double-double quotient `s / sqrt(2 * pi * ax)`.
    let q_hi = s_hi / den_hi;
    let prod_hi = q_hi * den_hi;
    let prod_lo = q_hi.mul_add(den_hi, -prod_hi) + q_hi * den_lo;
    let rem = (s_hi - prod_hi) + (s_lo - prod_lo);
    let q_lo = rem / den_hi;

    two_sum(q_hi, q_lo)
}

/// Exponentially scaled modified Bessel function of the first kind, order zero:
/// `exp(-|x|) * I_0(x)`.
///
/// Remains finite and accurate to `< 2 ULP` across `[0, 700]` (and for arbitrarily large `|x|`),
/// preventing overflow in ratios such as `I_0(beta * sqrt(1 - u^2)) / I_0(beta)`.
#[must_use]
pub fn bessel_i0e(x: f64) -> f64 {
    let ax = x.abs();

    if !ax.is_finite() {
        return if x.is_nan() { f64::NAN } else { 0.0 };
    }
    if ax == 0.0 {
        return 1.0;
    }

    if ax < 25.0 {
        let (s_hi, s_lo) = i0_power_series_dd(ax);
        let e = (-ax).exp();
        s_hi.mul_add(e, s_lo * e)
    } else {
        let (q_hi, q_lo) = i0e_asymptotic_dd(ax);
        q_hi + q_lo
    }
}

/// Modified Bessel function of the first kind, order zero: `I_0(x)`.
///
/// Accurate to `< 2 ULP` across `[0, 700]` and remains finite up to the IEEE-754 overflow
/// threshold (`|x| ≈ 713.986`).
#[must_use]
pub fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();

    if !ax.is_finite() {
        return if x.is_nan() { f64::NAN } else { f64::INFINITY };
    }
    if ax == 0.0 {
        return 1.0;
    }

    if ax < 25.0 {
        let (s_hi, s_lo) = i0_power_series_dd(ax);
        s_hi + s_lo
    } else if ax <= 709.0 {
        let (q_hi, q_lo) = i0e_asymptotic_dd(ax);
        let e = ax.exp();
        q_hi.mul_add(e, q_lo * e)
    } else {
        let (q_hi, q_lo) = i0e_asymptotic_dd(ax);
        let half_e = (0.5 * ax).exp();
        q_hi.mul_add(half_e, q_lo * half_e) * half_e
    }
}

/// Evaluate Chebyshev polynomial of the first kind `T_order(x)` for integer `order`.
#[inline]
fn chebyshev_t(order: usize, x: f64) -> f64 {
    let m = order as f64;

    if x.abs() <= 1.0 {
        (m * x.acos()).cos()
    } else if x > 1.0 {
        (m * x.acosh()).cosh()
    } else {
        let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
        sign * (m * (-x).acosh()).cosh()
    }
}

/// Generate a symmetric Dolph–Chebyshev window of length `m >= 1` with peak normalized to `1.0`.
fn dolph_chebyshev_symmetric(m: usize, atten_db: f64) -> Result<Vec<f64>, SpectralError> {
    if m <= 2 {
        return Ok(vec![1.0; m]);
    }

    let order = m - 1;
    let gamma = 10.0_f64.powf(atten_db / 20.0);
    if !gamma.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Dolph-Chebyshev attenuation overflows f64 range".into(),
        });
    }

    let beta = (gamma.acosh() / (order as f64)).cosh();
    if !beta.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Dolph-Chebyshev beta parameter overflowed f64".into(),
        });
    }

    let mut spectrum = Vec::with_capacity(m);
    let even = m.is_multiple_of(2);

    for k in 0..m {
        let x = beta * ((k as f64) / (m as f64)).sin_cos_pi().1;
        let p = chebyshev_t(order, x);
        if !p.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "Dolph-Chebyshev polynomial evaluation overflowed f64".into(),
            });
        }

        if even {
            let (s, c) = ((k as f64) / (m as f64)).sin_cos_pi();
            spectrum.push(Complex::new(p * c, p * s));
        } else {
            spectrum.push(Complex::new(p, 0.0));
        }
    }

    let plan = FftPlan::<f64>::new(m)?;
    plan.inverse_normalized_in_place(&mut spectrum)?;

    let shift = m.div_ceil(2);
    let mut w: Vec<f64> = (0..m).map(|i| spectrum[(i + shift) % m].re).collect();
    let peak = w.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

    if !peak.is_finite() || peak <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Dolph-Chebyshev window synthesis produced a non-finite or zero peak".into(),
        });
    }

    for v in &mut w {
        *v /= peak;
    }

    Ok(w)
}

impl<F: Float> WindowCoefficients<F> {
    /// Generate `len` window weights using the requested [`Window`] and [`WindowSymmetry`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `len == 0`, `Kaiser(beta)` has a
    /// negative or non-finite `beta`, `Tukey(alpha)` has `alpha` outside `[0, 1]`, or
    /// `DolphChebyshev(atten_db)` has a non-positive or non-finite attenuation.
    pub fn generate(
        window: Window,
        len: usize,
        symmetry: WindowSymmetry,
    ) -> Result<Self, SpectralError> {
        if len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "window length must be at least 1".into(),
            });
        }

        match window {
            Window::Kaiser(beta) if !beta.is_finite() || beta < 0.0 => {
                return Err(SpectralError::InvalidParameter {
                    message: "Kaiser window beta must be finite and nonnegative".into(),
                });
            }
            Window::Tukey(alpha) if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) => {
                return Err(SpectralError::InvalidParameter {
                    message: "Tukey window alpha must be finite and in [0, 1]".into(),
                });
            }
            Window::DolphChebyshev(atten_db) if !atten_db.is_finite() || atten_db <= 0.0 => {
                return Err(SpectralError::InvalidParameter {
                    message: "Dolph-Chebyshev attenuation must be positive and finite".into(),
                });
            }
            _ => {}
        }

        if let Window::DolphChebyshev(atten_db) = window {
            let full_len = match symmetry {
                WindowSymmetry::Symmetric => len,
                WindowSymmetry::Periodic => {
                    if len == 1 {
                        1
                    } else {
                        len.checked_add(1)
                            .ok_or_else(|| SpectralError::InvalidParameter {
                                message: "window length overflow".into(),
                            })?
                    }
                }
            };

            let raw = dolph_chebyshev_symmetric(full_len, atten_db)?;
            let mut weights = Vec::with_capacity(len);
            let mut sum_acc = Accumulator::<f64, Neumaier>::new();
            let mut pow_acc = Accumulator::<f64, Neumaier>::new();

            for &w_f64 in &raw[..len] {
                let w = F::from_f64(w_f64);
                let wf = w.to_f64();
                weights.push(w);
                sum_acc.add(wf);
                pow_acc.add_product(wf, wf);
            }

            return Ok(Self {
                weights,
                sum: sum_acc.total(),
                power_sum: pow_acc.total(),
            });
        }

        let denom = match symmetry {
            WindowSymmetry::Periodic => len as f64,
            WindowSymmetry::Symmetric => {
                if len == 1 {
                    1.0
                } else {
                    (len - 1) as f64
                }
            }
        };

        let i0e_beta = match window {
            Window::Kaiser(beta) => bessel_i0e(beta),
            _ => 1.0,
        };

        let mut weights = Vec::with_capacity(len);
        let mut sum_acc = Accumulator::<f64, Neumaier>::new();
        let mut pow_acc = Accumulator::<f64, Neumaier>::new();

        for i in 0..len {
            let w_f64 = if len == 1 {
                1.0
            } else {
                let frac = (i as f64) / denom; // in [0, 1] or [0, (N-1)/N]
                let t2 = 2.0 * frac;

                match window {
                    Window::Rectangular => 1.0,
                    Window::Hann => 0.5 * (1.0 - t2.sin_cos_pi().1),
                    Window::Hamming => 0.54 - 0.46 * t2.sin_cos_pi().1,
                    Window::Blackman => {
                        0.42 - 0.5 * t2.sin_cos_pi().1 + 0.08 * (2.0 * t2).sin_cos_pi().1
                    }
                    Window::BlackmanHarris4 => {
                        0.35875 - 0.48829 * t2.sin_cos_pi().1 + 0.14128 * (2.0 * t2).sin_cos_pi().1
                            - 0.01168 * (3.0 * t2).sin_cos_pi().1
                    }
                    Window::Nuttall => {
                        0.3635819 - 0.4891775 * t2.sin_cos_pi().1
                            + 0.1365995 * (2.0 * t2).sin_cos_pi().1
                            - 0.0106411 * (3.0 * t2).sin_cos_pi().1
                    }
                    Window::FlatTop => {
                        0.215_578_95 - 0.416_631_58 * t2.sin_cos_pi().1
                            + 0.277_263_158 * (2.0 * t2).sin_cos_pi().1
                            - 0.083_578_947 * (3.0 * t2).sin_cos_pi().1
                            + 0.006_947_368 * (4.0 * t2).sin_cos_pi().1
                    }
                    Window::Kaiser(beta) => {
                        let u = 2.0 * frac - 1.0;
                        let arg = (1.0 - u * u).max(0.0).sqrt();

                        // exp(-beta*arg)*I_0(beta*arg) / (exp(-beta)*I_0(beta)) * exp(beta*(arg - 1))
                        // Since arg <= 1, beta * (arg - 1) <= 0 and never overflows even for huge beta.
                        (bessel_i0e(beta * arg) / i0e_beta) * (beta * (arg - 1.0)).exp()
                    }
                    Window::Tukey(alpha) => {
                        if alpha <= 0.0 {
                            1.0
                        } else if alpha >= 1.0 {
                            0.5 * (1.0 - t2.sin_cos_pi().1)
                        } else {
                            let half_a = 0.5 * alpha;
                            if frac < half_a {
                                0.5 * (1.0 - (frac / half_a).sin_cos_pi().1)
                            } else if frac <= 1.0 - half_a {
                                1.0
                            } else {
                                0.5 * (1.0 - ((1.0 - frac) / half_a).sin_cos_pi().1)
                            }
                        }
                    }
                    Window::DolphChebyshev(_) => unreachable!(),
                }
            };

            let w = F::from_f64(w_f64);
            let wf = w.to_f64();
            weights.push(w);
            sum_acc.add(wf);
            pow_acc.add_product(wf, wf);
        }

        Ok(Self {
            weights,
            sum: sum_acc.total(),
            power_sum: pow_acc.total(),
        })
    }

    /// Borrow the raw window weights.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[F] {
        &self.weights
    }

    /// Number of samples in the window.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Always `false` for valid windows.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// Sum of window weights `sum_n w[n]`.
    #[must_use]
    #[inline]
    pub fn sum(&self) -> f64 {
        self.sum
    }

    /// Sum of squared window weights `sum_n w[n]^2`.
    #[must_use]
    #[inline]
    pub fn power_sum(&self) -> f64 {
        self.power_sum
    }

    /// Coherent amplitude gain `sum(w) / N`.
    #[must_use]
    #[inline]
    pub fn coherent_gain(&self) -> f64 {
        self.sum / (self.weights.len() as f64)
    }

    /// Equivalent noise bandwidth in DFT bins: `N * sum(w^2) / sum(w)^2`.
    #[must_use]
    #[inline]
    pub fn enbw(&self) -> f64 {
        (self.weights.len() as f64) * self.power_sum / (self.sum * self.sum)
    }

    /// Multiply `input` elementwise by this window into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`.
    pub fn apply_into(&self, input: &[F], output: &mut [F]) -> Result<(), SpectralError> {
        if input.len() != self.weights.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.weights.len(),
                actual: input.len(),
            });
        }

        if output.len() != self.weights.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.weights.len(),
                actual: output.len(),
            });
        }

        for ((dst, &src), &w) in output.iter_mut().zip(input.iter()).zip(self.weights.iter()) {
            *dst = src * w;
        }

        Ok(())
    }

    /// Multiply `data` in place by this window.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn apply_in_place(&self, data: &mut [F]) -> Result<(), SpectralError> {
        if data.len() != self.weights.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.weights.len(),
                actual: data.len(),
            });
        }

        for (dst, &w) in data.iter_mut().zip(self.weights.iter()) {
            *dst *= w;
        }

        Ok(())
    }

    /// Multiply complex `input` elementwise by this real window into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`.
    pub fn apply_complex_into(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), SpectralError> {
        if input.len() != self.weights.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.weights.len(),
                actual: input.len(),
            });
        }

        if output.len() != self.weights.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.weights.len(),
                actual: output.len(),
            });
        }

        for ((dst, &src), &w) in output.iter_mut().zip(input.iter()).zip(self.weights.iter()) {
            *dst = Complex::new(src.re * w, src.im * w);
        }

        Ok(())
    }

    /// Multiply complex `data` in place by this real window.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn apply_complex_in_place(&self, data: &mut [Complex<F>]) -> Result<(), SpectralError> {
        if data.len() != self.weights.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.weights.len(),
                actual: data.len(),
            });
        }

        for (dst, &w) in data.iter_mut().zip(self.weights.iter()) {
            *dst = Complex::new(dst.re * w, dst.im * w);
        }

        Ok(())
    }
}
