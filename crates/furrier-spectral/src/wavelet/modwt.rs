//! Undecimated Maximal Overlap Discrete Wavelet Transform (`MODWT` / `IMODWT`)
//! using circular à-trous filtering.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::FRAC_1_SQRT_2;

use broomstick_core::Float;

use crate::SpectralError;

use super::WaveletFamily;
use super::filters::{MAX_ORTHO_TAPS, build_ortho_dec_hi, resolve_ortho_filter};

/// Multi-level undecimated Maximal Overlap Discrete Wavelet Transform (`MODWT`) coefficients
/// produced by [`modwt_1d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Modwt1D<F> {
    /// Coarsest-level scaling coefficients `V_J` (length `signal_len`).
    pub approx: Vec<F>,
    /// Wavelet detail bands ordered from finest (`details[0]` = `W_1`) to coarsest
    /// (`details[levels - 1]` = `W_J`), each of length `signal_len`.
    pub details: Vec<Vec<F>>,
    /// Original signal length `N`.
    pub signal_len: usize,
}

/// Resolve the orthogonal scaling filter required by MODWT, rejecting biorthogonal families.
fn resolve_modwt_filter(family: WaveletFamily) -> Result<&'static [f64], SpectralError> {
    match resolve_ortho_filter(family)? {
        Some(h) => Ok(h),
        None => Err(SpectralError::InvalidParameter {
            message:
                "MODWT requires an orthogonal wavelet family (Haar, Daubechies, Symlet, or Coiflet)"
                    .into(),
        }),
    }
}

/// Build rescaled MODWT scaling and wavelet filters `(h_tilde, g_tilde) = (h, g) / sqrt(2)`.
fn build_modwt_filters(h: &[f64]) -> ([f64; MAX_ORTHO_TAPS], [f64; MAX_ORTHO_TAPS]) {
    let g_raw = build_ortho_dec_hi(h);
    let mut h_tilde = [0.0_f64; MAX_ORTHO_TAPS];
    let mut g_tilde = [0.0_f64; MAX_ORTHO_TAPS];

    for ((ht, gt), (&hk, &gk)) in h_tilde
        .iter_mut()
        .zip(g_tilde.iter_mut())
        .zip(h.iter().zip(g_raw.iter()))
    {
        *ht = hk * FRAC_1_SQRT_2;
        *gt = gk * FRAC_1_SQRT_2;
    }

    (h_tilde, g_tilde)
}

/// Compute a multi-level undecimated Maximal Overlap Discrete Wavelet Transform (`MODWT`)
/// using circular à-trous filtering.
///
/// Uses rescaled filters `h_tilde = h / sqrt(2)` and `g_tilde = g / sqrt(2)` at dyadic stride
/// `2^(j - 1)` for level `j = 1..=levels`, preserving signal energy exactly
/// (`||x||^2 = ||V_J||^2 + sum_j ||W_j||^2`) and inverting exactly via [`imodwt_1d`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `levels == 0`, `family`
/// is biorthogonal ([`WaveletFamily::BiorCdf97`]), or the wavelet family order is out of range.
pub fn modwt_1d<F: Float>(
    signal: &[F],
    family: WaveletFamily,
    levels: usize,
) -> Result<Modwt1D<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "modwt_1d requires a non-empty input signal".into(),
        });
    }

    if levels == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "modwt_1d requires levels >= 1".into(),
        });
    }

    let h = resolve_modwt_filter(family)?;
    let l = h.len();
    let (h_tilde, g_tilde) = build_modwt_filters(h);

    let n = signal.len();
    let mut v_cur: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let mut v_next = vec![0.0_f64; n];
    let mut details = Vec::with_capacity(levels);
    let mut stride = 1 % n;

    for _ in 0..levels {
        let mut w_level = Vec::with_capacity(n);

        for (t, v_out) in v_next.iter_mut().enumerate() {
            let mut v_sum = 0.0_f64;
            let mut w_sum = 0.0_f64;
            let mut offset = 0usize;

            for (&hk, &gk) in h_tilde[..l].iter().zip(g_tilde[..l].iter()) {
                let idx = if t >= offset {
                    t - offset
                } else {
                    t + n - offset
                };
                let sample = v_cur[idx];

                v_sum += hk * sample;
                w_sum += gk * sample;

                offset += stride;

                if offset >= n {
                    offset -= n;
                }
            }

            *v_out = v_sum;
            w_level.push(F::from_f64(w_sum));
        }

        details.push(w_level);
        core::mem::swap(&mut v_cur, &mut v_next);

        stride = (stride * 2) % n;
    }

    Ok(Modwt1D {
        approx: v_cur.into_iter().map(F::from_f64).collect(),
        details,
        signal_len: n,
    })
}

/// Reconstruct a 1D signal from a multi-level [`Modwt1D`] decomposition.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dec.signal_len == 0`, `dec.details` is
/// empty, `family` is biorthogonal ([`WaveletFamily::BiorCdf97`]), or the wavelet family order
/// is out of range, or [`SpectralError::LengthMismatch`] if `dec.approx` or any band in
/// `dec.details` does not have length `dec.signal_len`.
pub fn imodwt_1d<F: Float>(
    dec: &Modwt1D<F>,
    family: WaveletFamily,
) -> Result<Vec<F>, SpectralError> {
    let n = dec.signal_len;

    if n == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "imodwt_1d requires signal_len >= 1".into(),
        });
    }

    if dec.details.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "imodwt_1d requires at least one decomposition level".into(),
        });
    }

    if dec.approx.len() != n {
        return Err(SpectralError::LengthMismatch {
            expected: n,
            actual: dec.approx.len(),
        });
    }

    for detail in &dec.details {
        if detail.len() != n {
            return Err(SpectralError::LengthMismatch {
                expected: n,
                actual: detail.len(),
            });
        }
    }

    let h = resolve_modwt_filter(family)?;
    let l = h.len();
    let (h_tilde, g_tilde) = build_modwt_filters(h);

    let levels = dec.details.len();
    let mut strides = Vec::with_capacity(levels);
    let mut s = 1 % n;

    for _ in 0..levels {
        strides.push(s);
        s = (s * 2) % n;
    }

    let mut v_cur: Vec<f64> = dec.approx.iter().map(|v| v.to_f64()).collect();
    let mut v_prev = vec![0.0_f64; n];

    for level in (0..levels).rev() {
        let stride = strides[level];
        let w_band = &dec.details[level];

        for (t, v_out) in v_prev.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            let mut offset = 0usize;

            for (&hk, &gk) in h_tilde[..l].iter().zip(g_tilde[..l].iter()) {
                let idx = if t + offset < n {
                    t + offset
                } else {
                    t + offset - n
                };

                sum += hk * v_cur[idx] + gk * w_band[idx].to_f64();

                offset += stride;

                if offset >= n {
                    offset -= n;
                }
            }

            *v_out = sum;
        }

        core::mem::swap(&mut v_cur, &mut v_prev);
    }

    Ok(v_cur.into_iter().map(F::from_f64).collect())
}
