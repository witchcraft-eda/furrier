//! Phase unwrapping (radians & degrees) and group delay computation.

use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::SpectralError;

/// Unwrap phase discontinuities exceeding `period / 2` in place.
///
/// Accumulates an integer wrap count in `f64` so long sweeps (especially in `f32`)
/// do not suffer floating-point offset drift, and skips non-finite samples without
/// poisoning subsequent finite entries.
fn unwrap_with_period<F: Float>(phase: &mut [F], period_f64: f64) {
    if phase.len() < 2 {
        return;
    }

    let half = 0.5 * period_f64;
    let mut wrap_count: i64 = 0;
    let mut prev_finite: Option<f64> = None;

    for slot in phase.iter_mut() {
        let cur_raw = slot.to_f64();
        if !cur_raw.is_finite() {
            continue;
        }

        if let Some(prev) = prev_finite {
            let diff = cur_raw - prev;
            if diff > half {
                let wraps = ((diff + half) / period_f64).floor() as i64;
                wrap_count = wrap_count.saturating_sub(wraps);
            } else if diff < -half {
                let wraps = ((-diff + half) / period_f64).floor() as i64;
                wrap_count = wrap_count.saturating_add(wraps);
            }
        }

        prev_finite = Some(cur_raw);
        *slot = F::from_f64(cur_raw + (wrap_count as f64) * period_f64);
    }
}

/// Unwrap a radian phase sequence in place by adding multiples of `2 * pi`
/// whenever adjacent steps jump by more than `pi`.
pub fn unwrap_phase_in_place<F: Float>(phase_rad: &mut [F]) {
    unwrap_with_period(phase_rad, core::f64::consts::TAU);
}

/// Return an unwrapped copy of a radian phase sequence.
#[must_use]
pub fn unwrap_phase<F: Float>(wrapped_rad: &[F]) -> Vec<F> {
    let mut out = wrapped_rad.to_vec();
    unwrap_phase_in_place(&mut out);
    out
}

/// Unwrap a degree phase sequence in place by adding multiples of `360`
/// whenever adjacent steps jump by more than `180`.
pub fn unwrap_phase_deg_in_place<F: Float>(phase_deg: &mut [F]) {
    unwrap_with_period(phase_deg, 360.0);
}

/// Return an unwrapped copy of a degree phase sequence.
#[must_use]
pub fn unwrap_phase_deg<F: Float>(wrapped_deg: &[F]) -> Vec<F> {
    let mut out = wrapped_deg.to_vec();
    unwrap_phase_deg_in_place(&mut out);
    out
}

/// Estimate group delay `tau_g(omega) = -d(phase) / d(omega)` on a strictly
/// increasing angular-frequency grid `omega_rad_s` (rad/s) and unwrapped phase (rad).
///
/// Uses second-order non-uniform central differences at interior points and
/// one-sided differences at endpoints.
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 points, or non-increasing frequencies.
pub fn group_delay<F: Float>(
    omega_rad_s: &[F],
    unwrapped_phase_rad: &[F],
) -> Result<Vec<F>, SpectralError> {
    if omega_rad_s.len() != unwrapped_phase_rad.len() {
        return Err(SpectralError::LengthMismatch {
            expected: omega_rad_s.len(),
            actual: unwrapped_phase_rad.len(),
        });
    }

    let n = omega_rad_s.len();
    if n < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "group_delay requires at least 2 frequency points".into(),
        });
    }

    for i in 1..n {
        if !omega_rad_s[i].is_finite()
            || !omega_rad_s[i - 1].is_finite()
            || omega_rad_s[i] <= omega_rad_s[i - 1]
        {
            return Err(SpectralError::InvalidParameter {
                message: "omega_rad_s must be finite and strictly increasing".into(),
            });
        }
    }

    let mut tau = Vec::with_capacity(n);

    for i in 0..n {
        let dphi_dw = if i == 0 {
            (unwrapped_phase_rad[1] - unwrapped_phase_rad[0]) / (omega_rad_s[1] - omega_rad_s[0])
        } else if i == n - 1 {
            (unwrapped_phase_rad[n - 1] - unwrapped_phase_rad[n - 2])
                / (omega_rad_s[n - 1] - omega_rad_s[n - 2])
        } else {
            let h0 = omega_rad_s[i] - omega_rad_s[i - 1];
            let h1 = omega_rad_s[i + 1] - omega_rad_s[i];
            let s0 = (unwrapped_phase_rad[i] - unwrapped_phase_rad[i - 1]) / h0;
            let s1 = (unwrapped_phase_rad[i + 1] - unwrapped_phase_rad[i]) / h1;
            (h1 * s0 + h0 * s1) / (h0 + h1)
        };

        tau.push(-dphi_dw);
    }

    Ok(tau)
}

/// Estimate group delay `tau_g(f) = -(1 / (2*pi)) * d(phase_rad) / df` (seconds) on a
/// strictly increasing frequency grid `freqs_hz` (Hz) and unwrapped phase (radians).
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 points, or non-increasing/non-finite frequencies.
pub fn group_delay_hz<F: Float>(
    freqs_hz: &[F],
    unwrapped_phase_rad: &[F],
) -> Result<Vec<F>, SpectralError> {
    let mut tau = group_delay(freqs_hz, unwrapped_phase_rad)?;
    let inv_tau = F::from_f64(1.0 / core::f64::consts::TAU);

    for t in &mut tau {
        *t *= inv_tau;
    }

    Ok(tau)
}

/// Estimate group delay `tau_g(f) = -(1 / 360) * d(phase_deg) / df` (seconds) on a
/// strictly increasing frequency grid `freqs_hz` (Hz) and phase in degrees.
///
/// When `unwrap` is `true`, unwraps `phase_deg` via [`unwrap_phase_deg`] before differentiating.
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 points, or non-increasing/non-finite frequencies.
pub fn group_delay_deg_hz<F: Float>(
    freqs_hz: &[F],
    phase_deg: &[F],
    unwrap: bool,
) -> Result<Vec<F>, SpectralError> {
    let owned;
    let phase = if unwrap {
        owned = unwrap_phase_deg(phase_deg);
        &owned[..]
    } else {
        phase_deg
    };

    let mut tau = group_delay(freqs_hz, phase)?;
    let inv_360 = F::from_f64(1.0 / 360.0);

    for t in &mut tau {
        *t *= inv_360;
    }

    Ok(tau)
}

/// Estimate group delay `tau_g(f) = -(1 / (2*pi)) * d(arg(H(f))) / df` (seconds) directly
/// from a complex frequency response `response` on a strictly increasing `freqs_hz` grid (Hz).
///
/// # Errors
///
/// Rejects mismatched lengths, fewer than 2 points, or non-increasing/non-finite frequencies.
pub fn group_delay_from_response<F: Float>(
    freqs_hz: &[F],
    response: &[Complex<F>],
) -> Result<Vec<F>, SpectralError> {
    if freqs_hz.len() != response.len() {
        return Err(SpectralError::LengthMismatch {
            expected: freqs_hz.len(),
            actual: response.len(),
        });
    }

    let mut phase: Vec<F> = response
        .iter()
        .map(|z| F::from_f64(z.im.to_f64().atan2(z.re.to_f64())))
        .collect();

    unwrap_phase_in_place(&mut phase);
    group_delay_hz(freqs_hz, &phase)
}
