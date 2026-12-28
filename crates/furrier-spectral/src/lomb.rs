//! Lomb–Scargle periodogram for unevenly sampled time series.
//!
//! Implements both the generalized floating-mean Lomb–Scargle periodogram (Zechmeister &
//! Kürster 2009) when `fit_mean` is `true` and Townsend's (2010) classical formulation when
//! `fit_mean` is `false`. Directly analyzes adaptive-timestep transient waveforms (such as
//! SPICE outputs) without uniform-grid resampling artifacts.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
use broomstick_core::Float;
use broomstick_sum::{Accumulator, Neumaier};
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan, next_fast_len};

use crate::{SpectralError, check_stack};

/// Normalization convention for [`lomb_scargle`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LombScargleNorm {
    /// Dimensionless variance-normalized periodogram in `[0, 1]` (Astropy / SciPy `standard`):
    /// `P(f) = (chi^2_0 - chi^2(f)) / chi^2_0`.
    #[default]
    Standard,

    /// Unnormalized power spectral density `0.5 * (chi^2_0 - chi^2(f))` (SciPy `lombscargle` default).
    Psd,

    /// Sine-wave amplitude spectrum `sqrt(4 * P_psd / N)` recovering peak amplitude `A` of a
    /// pure sinusoid `A * cos(2*pi*f*t + phi)`.
    Amplitude,
}

/// Output of [`lomb_scargle`] evaluated on an arbitrary set of query frequencies.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LombScargleReport<F> {
    /// Query frequencies in Hz matching the caller's `freqs_hz`.
    pub freqs: Vec<F>,

    /// Periodogram values under the requested [`LombScargleNorm`].
    pub power: Vec<F>,
}

/// Compute the Lomb–Scargle periodogram of an unevenly sampled signal `(times, values)` at
/// arbitrary query frequencies `freqs_hz` (in Hz).
///
/// When `fit_mean` is `true`, uses the Zechmeister & Kürster (2009) generalized floating-mean
/// formulation (`a cos(omega t) + b sin(omega t) + c`), which eliminates DC-offset bias and
/// low-frequency leakage on non-uniform adaptive-timestep traces. When `fit_mean` is `false`,
/// uses Townsend's (2010) classical zero-mean formulation (`a cos(omega t) + b sin(omega t)`).
/// All sums use Neumaier compensated accumulation.
///
/// ```rust
/// use furrier_spectral::{LombScargleNorm, lomb_scargle};
///
/// // Unevenly spaced timestamps sampling a DC-biased 10 Hz unit-amplitude cosine.
/// let times: Vec<f64> = (0..128)
///     .map(|i| (i as f64) * 0.004 + 0.0007 * ((i as f64) * 1.3).sin())
///     .collect();
/// let values: Vec<f64> = times
///     .iter()
///     .map(|&t| 1.5 + (core::f64::consts::TAU * 10.0 * t + 0.4).cos())
///     .collect();
/// let freqs = [5.0_f64, 10.0, 15.0];
/// let rep = lomb_scargle(&times, &values, &freqs, true, LombScargleNorm::Standard).unwrap();
/// assert!((rep.power[1] - 1.0).abs() < 1e-12);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != values.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 samples are provided or any frequency
/// is non-finite or negative.
pub fn lomb_scargle<F: Float>(
    times: &[F],
    values: &[F],
    freqs_hz: &[F],
    fit_mean: bool,
    norm: LombScargleNorm,
) -> Result<LombScargleReport<F>, SpectralError> {
    if times.len() != values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: values.len(),
        });
    }

    let n = times.len();
    if n < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle requires at least 2 samples".into(),
        });
    }

    for &f in freqs_hz {
        let fv = f.to_f64();
        if !fv.is_finite() || fv < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "lomb_scargle frequencies must be finite and non-negative".into(),
            });
        }
    }

    let mut mean_acc = Accumulator::<f64, Neumaier>::new();
    if fit_mean {
        for &v in values {
            mean_acc.add(v.to_f64());
        }
    }

    let mean = if fit_mean {
        mean_acc.total() / (n as f64)
    } else {
        0.0
    };

    let mut y = Vec::with_capacity(n);
    let mut yy_acc = Accumulator::<f64, Neumaier>::new();
    for &v in values {
        let yi = v.to_f64() - mean;
        y.push(yi);
        yy_acc.add_product(yi, yi);
    }

    let yy = yy_acc.total();
    let inv_n = 1.0 / (n as f64);
    let denom_floor = 1e-13 * (n as f64);

    let t64: Vec<f64> = times.iter().map(|v| v.to_f64()).collect();
    let mut power = vec![F::ZERO; freqs_hz.len()];

    if yy <= 0.0 {
        return Ok(LombScargleReport {
            freqs: freqs_hz.to_vec(),
            power,
        });
    }

    let cfg = LombScaleCfg {
        yy,
        n,
        denom_floor,
        norm,
    };

    for (idx, &f_hz) in freqs_hz.iter().enumerate() {
        let freq = f_hz.to_f64();
        if freq == 0.0 {
            if fit_mean {
                power[idx] = F::ZERO;
            } else {
                let mut sum_y = Accumulator::<f64, Neumaier>::new();
                for &yi in &y {
                    sum_y.add(yi);
                }

                let sy = sum_y.total();
                let p_psd = 0.5 * (sy * sy) * inv_n;
                power[idx] = F::from_f64(scale_lomb(p_psd, yy, n, norm));
            }
            continue;
        }

        let omega = core::f64::consts::TAU * freq;
        let mut yc = Accumulator::<f64, Neumaier>::new();
        let mut ys = Accumulator::<f64, Neumaier>::new();
        let mut cc = Accumulator::<f64, Neumaier>::new();
        let mut cs = Accumulator::<f64, Neumaier>::new();
        let mut c_sum = Accumulator::<f64, Neumaier>::new();
        let mut s_sum = Accumulator::<f64, Neumaier>::new();

        for (&ti, &yi) in t64.iter().zip(y.iter()) {
            let arg = omega * ti;
            let (s, c) = arg.sin_cos();

            yc.add_product(yi, c);
            ys.add_product(yi, s);
            cc.add_product(c, c);
            cs.add_product(c, s);

            if fit_mean {
                c_sum.add(c);
                s_sum.add(s);
            }
        }

        let yc_v = yc.total();
        let ys_v = ys.total();
        let cc_raw = cc.total();
        let ss_raw = (n as f64) - cc_raw;
        let cs_raw = cs.total();

        let (cc_v, ss_v, cs_v) = if fit_mean {
            let cv = c_sum.total();
            let sv = s_sum.total();
            (
                cc_raw - cv * cv * inv_n,
                ss_raw - sv * sv * inv_n,
                cs_raw - cv * sv * inv_n,
            )
        } else {
            (cc_raw, ss_raw, cs_raw)
        };

        // Diagonalizing time shift: tan(2 * omega * tau) = 2 * CS / (CC - SS)
        power[idx] = F::from_f64(eval_lomb_bin(
            LombBinSums {
                yc: yc_v,
                ys: ys_v,
                cc: cc_v,
                ss: ss_v,
                cs: cs_v,
            },
            cfg,
        ));
    }

    Ok(LombScargleReport {
        freqs: freqs_hz.to_vec(),
        power,
    })
}

/// Fast $O((N + M) \log M)$ Lomb–Scargle periodogram on a uniform frequency grid
/// `f_k = k * df` (`k = 1..=n_freqs`) up to `>= f_max_hz` via Press–Rybicki (1989)
/// 8-point periodic Lagrange extirpolation and `RfftPlan`.
///
/// The frequency spacing is `df = 1 / (oversample * (t_max - t_min))` and
/// `n_freqs = ceil(f_max_hz / df)`. Supports both floating-mean (`fit_mean = true`,
/// Zechmeister & Kürster 2009) and classical (`fit_mean = false`) formulations across
/// all [`LombScargleNorm`] modes, agreeing with exact [`lomb_scargle`] to better than
/// `1e-5` across the full band while scaling to tens of thousands of samples and bins.
///
/// ```rust
/// use furrier_spectral::{LombScargleNorm, lomb_scargle_fast};
///
/// let times: Vec<f64> = (0..512)
///     .map(|i| (i as f64) * 0.002 + 0.0004 * ((i as f64) * 1.7).sin())
///     .collect();
/// let values: Vec<f64> = times
///     .iter()
///     .map(|&t| 1.2 + (core::f64::consts::TAU * 25.0 * t + 0.3).cos())
///     .collect();
///
/// let rep = lomb_scargle_fast(&times, &values, 60.0, 8, true, LombScargleNorm::Standard).unwrap();
/// let (peak_idx, &peak_val) = rep
///     .power
///     .iter()
///     .enumerate()
///     .max_by(|a, b| a.1.total_cmp(b.1))
///     .unwrap();
/// assert!((rep.freqs[peak_idx] - 25.0).abs() < 0.25);
/// assert!(peak_val > 0.98);
/// ```
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != values.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 samples are provided, timestamps are
/// non-finite or have zero span, `f_max_hz <= 0` or non-finite, or `oversample == 0`.
pub fn lomb_scargle_fast<F: Float>(
    times: &[F],
    values: &[F],
    f_max_hz: F,
    oversample: usize,
    fit_mean: bool,
    norm: LombScargleNorm,
) -> Result<LombScargleReport<F>, SpectralError> {
    if times.len() != values.len() {
        return Err(SpectralError::LengthMismatch {
            expected: times.len(),
            actual: values.len(),
        });
    }

    if times.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle_fast requires at least 2 samples".into(),
        });
    }

    if oversample == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle_fast oversample must be >= 1".into(),
        });
    }

    let f_max = f_max_hz.to_f64();
    if !f_max.is_finite() || f_max <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle_fast f_max_hz must be finite and positive".into(),
        });
    }

    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;

    for &t in times {
        let tv = t.to_f64();
        if !tv.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "lomb_scargle_fast timestamps must be finite".into(),
            });
        }

        if tv < t_min {
            t_min = tv;
        }
        if tv > t_max {
            t_max = tv;
        }
    }

    let span = t_max - t_min;
    if !span.is_finite() || span <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle_fast timestamps must have strictly positive time span".into(),
        });
    }

    let df = 1.0 / ((oversample as f64) * span);
    let n_freqs_f = Float::ceil(f_max / df);
    if !n_freqs_f.is_finite() || n_freqs_f < 1.0 || n_freqs_f > (usize::MAX / 24) as f64 {
        return Err(SpectralError::InvalidParameter {
            message: "lomb_scargle_fast frequency grid size overflows".into(),
        });
    }

    lomb_scargle_fast_grid(
        times,
        values,
        F::from_f64(df),
        n_freqs_f as usize,
        fit_mean,
        norm,
    )
}

/// Reusable Press–Rybicki fast Lomb–Scargle plan caching the extirpolation [`RfftPlan`]s for a
/// fixed uniform positive frequency grid `f_k = k * df_hz` (`k = 1..=num_freqs`).
///
/// Eliminates repeated `RfftPlan` construction and heap allocations across repeated non-uniform
/// waveform captures (such as SPICE corner sweeps or sliding transient windows).
#[derive(Clone, Debug)]
pub struct LombScarglePlan {
    df_hz: f64,
    n_freqs: usize,
    fit_mean: bool,
    norm: LombScargleNorm,
    nfft_y: usize,
    nfft_w: usize,
    plan_y: RfftPlan<f64>,
    plan_w: RfftPlan<f64>,
}

impl LombScarglePlan {
    /// Construct a reusable fast Lomb–Scargle plan for frequency grid `f_k = k * df_hz`
    /// (`k = 1..=n_freqs`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `df_hz <= 0` or non-finite, or if the
    /// internal FFT grid size overflows, or [`SpectralError::Fft`] on internal FFT plan failure.
    pub fn new(
        df_hz: f64,
        n_freqs: usize,
        fit_mean: bool,
        norm: LombScargleNorm,
    ) -> Result<Self, SpectralError> {
        if !df_hz.is_finite() || df_hz <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "LombScarglePlan df_hz must be finite and positive".into(),
            });
        }

        let half_target_y = n_freqs
            .max(1)
            .checked_mul(6)
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "LombScarglePlan FFT size overflow".into(),
            })?
            .max(8);
        let half_y = next_fast_len(half_target_y);
        let nfft_y = half_y
            .checked_mul(2)
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "LombScarglePlan FFT size overflow".into(),
            })?;
        let nfft_w = nfft_y
            .checked_mul(2)
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "LombScarglePlan FFT size overflow".into(),
            })?;

        let plan_y = RfftPlan::<f64>::new(nfft_y)?;
        let plan_w = RfftPlan::<f64>::new(nfft_w)?;

        Ok(Self {
            df_hz,
            n_freqs,
            fit_mean,
            norm,
            nfft_y,
            nfft_w,
            plan_y,
            plan_w,
        })
    }

    /// Uniform frequency grid spacing `df_hz` in Hz.
    #[must_use]
    #[inline]
    pub const fn df_hz(&self) -> f64 {
        self.df_hz
    }

    /// Number of positive query frequencies `f_k = k * df_hz` (`k = 1..=n_freqs`).
    #[must_use]
    #[inline]
    pub const fn num_freqs(&self) -> usize {
        self.n_freqs
    }

    /// Whether floating-mean centering (Zechmeister–Kürster 2009) is enabled.
    #[must_use]
    #[inline]
    pub const fn fit_mean(&self) -> bool {
        self.fit_mean
    }

    /// Output periodogram normalization mode.
    #[must_use]
    #[inline]
    pub const fn norm(&self) -> LombScargleNorm {
        self.norm
    }

    /// Materialize the uniform frequency axis `[df, 2*df, ..., n_freqs*df]` in Hz.
    #[must_use]
    pub fn freqs<F: Float>(&self) -> Vec<F> {
        (1..=self.n_freqs)
            .map(|k| F::from_f64((k as f64) * self.df_hz))
            .collect()
    }

    /// Minimum `dyn-stack` scratch requirement for [`Self::evaluate_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let grids = StackReq::all_of(&[
            StackReq::new::<f64>(self.nfft_y),
            StackReq::new::<f64>(self.nfft_w),
            StackReq::new::<Complex64>(self.plan_y.spectrum_len()),
            StackReq::new::<Complex64>(self.plan_w.spectrum_len()),
        ]);
        let ffts = self
            .plan_y
            .forward_scratch_req()
            .or(self.plan_w.forward_scratch_req());

        StackReq::all_of(&[grids, ffts])
    }

    /// Zero-allocation fast Lomb–Scargle evaluation writing `self.num_freqs()` power values into
    /// `power_out` using caller-provided `MemStack`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `times.len() != values.len()` or
    /// `power_out.len() != self.num_freqs()`, [`SpectralError::InvalidParameter`] if fewer than 2
    /// samples are provided or any timestamp is non-finite, or [`SpectralError::Fft`] on
    /// insufficient scratch or internal FFT error.
    pub fn evaluate_into_with_stack<F: Float>(
        &self,
        times: &[F],
        values: &[F],
        power_out: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if times.len() != values.len() {
            return Err(SpectralError::LengthMismatch {
                expected: times.len(),
                actual: values.len(),
            });
        }

        if power_out.len() != self.n_freqs {
            return Err(SpectralError::LengthMismatch {
                expected: self.n_freqs,
                actual: power_out.len(),
            });
        }

        let n = times.len();
        if n < 2 {
            return Err(SpectralError::InvalidParameter {
                message: "LombScarglePlan requires at least 2 samples".into(),
            });
        }

        let mut t_min = f64::INFINITY;
        for &t in times {
            let tv = t.to_f64();
            if !tv.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: "LombScarglePlan timestamps must be finite".into(),
                });
            }
            if tv < t_min {
                t_min = tv;
            }
        }

        if self.n_freqs == 0 {
            return Ok(());
        }

        check_stack(stack, self.scratch_req())?;

        let mut mean_acc = Accumulator::<f64, Neumaier>::new();
        if self.fit_mean {
            for &v in values {
                mean_acc.add(v.to_f64());
            }
        }

        let mean = if self.fit_mean {
            mean_acc.total() / (n as f64)
        } else {
            0.0
        };

        let mut yy_acc = Accumulator::<f64, Neumaier>::new();
        for &v in values {
            let yi = v.to_f64() - mean;
            yy_acc.add_product(yi, yi);
        }

        let yy = yy_acc.total();
        if yy <= 0.0 {
            power_out.fill(F::ZERO);
            return Ok(());
        }

        let (mut grid_y, rest) = stack.make_with(self.nfft_y, |_| 0.0_f64);
        let (mut grid_w, rest) = rest.make_with(self.nfft_w, |_| 0.0_f64);
        let (mut spec_y, rest) =
            rest.make_with(self.plan_y.spectrum_len(), |_| Complex64::new(0.0, 0.0));
        let (mut spec_w, fft_stack) =
            rest.make_with(self.plan_w.spectrum_len(), |_| Complex64::new(0.0, 0.0));

        let nfft_y_f = self.nfft_y as f64;
        let nfft_w_f = self.nfft_w as f64;

        for (&t, &v) in times.iter().zip(values.iter()) {
            let yi = v.to_f64() - mean;
            let phase = (t.to_f64() - t_min) * self.df_hz;
            let mut u = phase - Float::floor(phase);
            if u >= 1.0 || u < 0.0 {
                u = 0.0;
            }

            extirpolate_periodic_8(&mut grid_y, u * nfft_y_f, yi);
            extirpolate_periodic_8(&mut grid_w, u * nfft_w_f, 1.0);
        }

        self.plan_y
            .forward_with_stack(&grid_y, &mut spec_y, fft_stack)?;
        self.plan_w
            .forward_with_stack(&grid_w, &mut spec_w, fft_stack)?;

        let n_f = n as f64;
        let inv_n = 1.0 / n_f;
        let cfg = LombScaleCfg {
            yy,
            n,
            denom_floor: 1e-13 * n_f,
            norm: self.norm,
        };

        for k in 1..=self.n_freqs {
            let yc_v = spec_y[k].re;
            let ys_v = -spec_y[k].im;

            let c2_v = spec_w[2 * k].re;
            let s2_v = -spec_w[2 * k].im;

            let cc_raw = f64::midpoint(n_f, c2_v);
            let ss_raw = 0.5 * (n_f - c2_v);
            let cs_raw = 0.5 * s2_v;

            let (cc_v, ss_v, cs_v) = if self.fit_mean {
                let cv = spec_w[k].re;
                let sv = -spec_w[k].im;
                (
                    cc_raw - cv * cv * inv_n,
                    ss_raw - sv * sv * inv_n,
                    cs_raw - cv * sv * inv_n,
                )
            } else {
                (cc_raw, ss_raw, cs_raw)
            };

            power_out[k - 1] = F::from_f64(eval_lomb_bin(
                LombBinSums {
                    yc: yc_v,
                    ys: ys_v,
                    cc: cc_v,
                    ss: ss_v,
                    cs: cs_v,
                },
                cfg,
            ));
        }

        Ok(())
    }

    /// Zero-allocation fast Lomb–Scargle evaluation reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// See [`Self::evaluate_into_with_stack`].
    pub fn evaluate_into_with<F: Float>(
        &self,
        times: &[F],
        values: &[F],
        power_out: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.evaluate_into_with_stack(times, values, power_out, stack)
    }

    /// Evaluate the fast Lomb–Scargle periodogram returning a [`LombScargleReport`] and reusing
    /// scratch in `workspace`.
    ///
    /// # Errors
    ///
    /// See [`Self::evaluate_into_with_stack`].
    pub fn evaluate_with<F: Float>(
        &self,
        times: &[F],
        values: &[F],
        workspace: &mut FftWorkspace,
    ) -> Result<LombScargleReport<F>, SpectralError> {
        let mut power = vec![F::ZERO; self.n_freqs];
        self.evaluate_into_with(times, values, &mut power, workspace)?;

        Ok(LombScargleReport {
            freqs: self.freqs(),
            power,
        })
    }

    /// Evaluate the fast Lomb–Scargle periodogram returning a [`LombScargleReport`].
    ///
    /// # Errors
    ///
    /// See [`Self::evaluate_into_with_stack`].
    pub fn evaluate<F: Float>(
        &self,
        times: &[F],
        values: &[F],
    ) -> Result<LombScargleReport<F>, SpectralError> {
        let mut power = vec![F::ZERO; self.n_freqs];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.evaluate_into_with_stack(times, values, &mut power, MemStack::new(&mut mem))?;

        Ok(LombScargleReport {
            freqs: self.freqs(),
            power,
        })
    }
}

/// Fast $O((N + M) \log M)$ Lomb–Scargle periodogram evaluated on an explicit uniform
/// positive frequency grid `f_k = k * df_hz` for `k = 1..=n_freqs`.
///
/// Uses Press–Rybicki (1989) 8-point circular Lagrange extirpolation onto an even 7-smooth
/// FFT grid (at least `12 * n_freqs` for data sums and `24 * n_freqs` for window/double-angle
/// sums), yielding `< 1e-5` agreement with exact [`lomb_scargle`] across the full band.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `times.len() != values.len()`, or
/// [`SpectralError::InvalidParameter`] if fewer than 2 samples are provided, any timestamp
/// is non-finite, `df_hz <= 0` or non-finite, or the FFT grid size overflows.
pub fn lomb_scargle_fast_grid<F: Float>(
    times: &[F],
    values: &[F],
    df_hz: F,
    n_freqs: usize,
    fit_mean: bool,
    norm: LombScargleNorm,
) -> Result<LombScargleReport<F>, SpectralError> {
    let plan = LombScarglePlan::new(df_hz.to_f64(), n_freqs, fit_mean, norm)?;
    plan.evaluate(times, values)
}

/// 8-point circular Lagrange extirpolation onto `grid[0..nfft]` for `x in [0, nfft)`.
#[inline]
fn extirpolate_periodic_8(grid: &mut [f64], x: f64, val: f64) {
    const INV_DENOM: [f64; 8] = [
        -1.0 / 5040.0,
        1.0 / 720.0,
        -1.0 / 240.0,
        1.0 / 144.0,
        -1.0 / 144.0,
        1.0 / 240.0,
        -1.0 / 720.0,
        1.0 / 5040.0,
    ];

    let nfft = grid.len();
    let ix_f = Float::floor(x);
    let frac = x - ix_f;
    let ix = ix_f as isize;

    if frac < 1e-12 {
        grid[ix.rem_euclid(nfft as isize) as usize] += val;
        return;
    }

    if 1.0 - frac < 1e-12 {
        grid[(ix + 1).rem_euclid(nfft as isize) as usize] += val;
        return;
    }

    let base = ix - 3;
    let d = 3.0 + frac;

    let d0 = d;
    let d1 = d - 1.0;
    let d2 = d - 2.0;
    let d3 = d - 3.0;
    let d4 = d - 4.0;
    let d5 = d - 5.0;
    let d6 = d - 6.0;
    let d7 = d - 7.0;

    let prod = val * d0 * d1 * d2 * d3 * d4 * d5 * d6 * d7;
    let inv_d = [d0, d1, d2, d3, d4, d5, d6, d7];

    if base >= 0 && (base as usize) + 8 <= nfft {
        let b = base as usize;
        for j in 0..8usize {
            grid[b + j] += prod * INV_DENOM[j] / inv_d[j];
        }
    } else {
        let n_isize = nfft as isize;
        for j in 0..8usize {
            let idx = (base + j as isize).rem_euclid(n_isize) as usize;
            grid[idx] += prod * INV_DENOM[j] / inv_d[j];
        }
    }
}

#[derive(Clone, Copy)]
struct LombBinSums {
    yc: f64,
    ys: f64,
    cc: f64,
    ss: f64,
    cs: f64,
}

#[derive(Clone, Copy)]
struct LombScaleCfg {
    yy: f64,
    n: usize,
    denom_floor: f64,
    norm: LombScargleNorm,
}

#[inline]
fn eval_lomb_bin(sums: LombBinSums, cfg: LombScaleCfg) -> f64 {
    let LombBinSums { yc, ys, cc, ss, cs } = sums;
    let two_wt = (2.0 * cs).atan2(cc - ss);
    let wt = 0.5 * two_wt;
    let (st, ct) = wt.sin_cos();

    let yc_tau = ct * yc + st * ys;
    let ys_tau = ct * ys - st * yc;

    let c2 = ct * ct;
    let s2 = st * st;
    let two_sc = 2.0 * st * ct;

    let cc_tau = c2 * cc + two_sc * cs + s2 * ss;
    let ss_tau = c2 * ss - two_sc * cs + s2 * cc;

    let term_c = if cc_tau > cfg.denom_floor {
        (yc_tau * yc_tau) / cc_tau
    } else {
        0.0
    };
    let term_s = if ss_tau > cfg.denom_floor {
        (ys_tau * ys_tau) / ss_tau
    } else {
        0.0
    };

    let p_psd = f64::midpoint(term_c, term_s);
    scale_lomb(p_psd, cfg.yy, cfg.n, cfg.norm)
}

#[inline]
fn scale_lomb(p_psd: f64, yy: f64, n: usize, norm: LombScargleNorm) -> f64 {
    match norm {
        LombScargleNorm::Standard => (2.0 * p_psd / yy).clamp(0.0, 1.0),
        LombScargleNorm::Psd => p_psd.max(0.0),
        LombScargleNorm::Amplitude => (4.0 * p_psd / (n as f64)).max(0.0).sqrt(),
    }
}
