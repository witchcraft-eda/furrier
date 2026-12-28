//! Single-level 1D, multi-level 1D (`wavedec`/`waverec`), and single-level 2D separable
//! Discrete Wavelet Transforms (`DWT` / `IDWT`).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Float;

use crate::SpectralError;

use super::filters::{
    CDF97_ALPHA, CDF97_BETA, CDF97_DELTA, CDF97_GAMMA, CDF97_INV_ZETA, CDF97_ZETA,
    build_ortho_dec_hi, resolve_ortho_filter,
};
use super::{BoundaryMode, WaveletFamily};

/// Single-level 1D Discrete Wavelet Transform coefficients produced by [`dwt_1d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dwt1D<F> {
    /// Low-pass approximation coefficients.
    pub approx: Vec<F>,
    /// High-pass detail coefficients.
    pub detail: Vec<F>,
    /// Original 1D input signal length used to restore exact length in [`idwt_1d`].
    pub signal_len: usize,
}

/// Multi-level 1D Discrete Wavelet Transform decomposition produced by [`wavedec_1d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Wavedec1D<F> {
    /// Coarsest-level approximation coefficients.
    pub approx: Vec<F>,
    /// Detail subbands ordered from finest (`details[0]`, level 1) to coarsest
    /// (`details[levels - 1]`).
    pub details: Vec<Vec<F>>,
    /// Input length entering each decomposition level (`level_lens[0]` is the original signal
    /// length) for exact inverse reconstruction via [`waverec_1d`].
    pub level_lens: Vec<usize>,
}

/// Single-level 2D separable Discrete Wavelet Transform coefficients produced by [`dwt_2d`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Dwt2D<F> {
    /// Low-row, low-column approximation subband (row-major `subband_shape.0 * subband_shape.1`).
    pub ll: Vec<F>,
    /// Low-row, high-column vertical detail subband.
    pub lh: Vec<F>,
    /// High-row, low-column horizontal detail subband.
    pub hl: Vec<F>,
    /// High-row, high-column diagonal detail subband.
    pub hh: Vec<F>,
    /// Shape `(sub_rows, sub_cols)` of each of the four subbands.
    pub subband_shape: (usize, usize),
    /// Original 2D input image shape `(rows, cols)` for exact reconstruction via [`idwt_2d`].
    pub input_shape: (usize, usize),
}

/// Subband length produced by a single-level 1D orthogonal DWT.
#[inline]
fn ortho_subband_len(signal_len: usize, filter_len: usize, mode: BoundaryMode) -> usize {
    match mode {
        BoundaryMode::Periodic => signal_len.div_ceil(2),
        BoundaryMode::Symmetric | BoundaryMode::Zero => (signal_len + filter_len - 1) / 2,
    }
}

/// Fetch an extended sample from `x` at signed index `idx` under `mode`.
#[inline]
fn sample_extended(x: &[f64], idx: isize, mode: BoundaryMode) -> f64 {
    let n = x.len();

    match mode {
        BoundaryMode::Zero => {
            if idx >= 0 && (idx as usize) < n {
                x[idx as usize]
            } else {
                0.0
            }
        }
        BoundaryMode::Symmetric => {
            let period = (2 * n) as isize;
            let r = idx.rem_euclid(period) as usize;
            let j = if r < n { r } else { 2 * n - 1 - r };
            x[j]
        }
        BoundaryMode::Periodic => {
            let n_pad = if n.is_multiple_of(2) { n } else { n + 1 };
            let r = idx.rem_euclid(n_pad as isize) as usize;

            if r < n { x[r] } else { x[n - 1] }
        }
    }
}

/// Single-level 1D forward orthogonal DWT operating in `f64`.
fn dwt_1d_ortho_f64(x: &[f64], h: &[f64], mode: BoundaryMode) -> (Vec<f64>, Vec<f64>) {
    let l = h.len();
    let g = build_ortho_dec_hi(h);
    let out_len = ortho_subband_len(x.len(), l, mode);

    let mut approx = Vec::with_capacity(out_len);
    let mut detail = Vec::with_capacity(out_len);

    for m in 0..out_len {
        let center = (2 * m + 1) as isize;
        let mut a = 0.0_f64;
        let mut d = 0.0_f64;

        for (k, (&hk, &gk)) in h.iter().zip(g.iter()).enumerate() {
            let sample = sample_extended(x, center - (k as isize), mode);
            a += hk * sample;
            d += gk * sample;
        }

        approx.push(a);
        detail.push(d);
    }

    (approx, detail)
}

/// Single-level 1D inverse orthogonal DWT operating in `f64`.
fn idwt_1d_ortho_f64(
    approx: &[f64],
    detail: &[f64],
    signal_len: usize,
    h: &[f64],
    mode: BoundaryMode,
) -> Result<Vec<f64>, SpectralError> {
    let l = h.len();
    let expected_m = ortho_subband_len(signal_len, l, mode);

    if approx.len() != expected_m {
        return Err(SpectralError::LengthMismatch {
            expected: expected_m,
            actual: approx.len(),
        });
    }

    if detail.len() != expected_m {
        return Err(SpectralError::LengthMismatch {
            expected: expected_m,
            actual: detail.len(),
        });
    }

    let mut out = Vec::with_capacity(signal_len);

    match mode {
        BoundaryMode::Periodic => {
            for t in 0..signal_len {
                let k_start = t & 1;
                let hi_sign = if k_start == 0 { 1.0 } else { -1.0 };
                let mut sum = 0.0_f64;
                let mut k = k_start;

                while k < l {
                    let m = ((t + l - 2 - k) / 2) % expected_m;
                    sum += h[l - 1 - k] * approx[m] + hi_sign * h[k] * detail[m];
                    k += 2;
                }

                out.push(sum);
            }
        }
        BoundaryMode::Symmetric | BoundaryMode::Zero => {
            for t in 0..signal_len {
                let k_start = t & 1;
                let hi_sign = if k_start == 0 { 1.0 } else { -1.0 };
                let mut sum = 0.0_f64;
                let mut k = k_start;

                while k < l {
                    let m = (t + l - 2 - k) / 2;
                    sum += h[l - 1 - k] * approx[m] + hi_sign * h[k] * detail[m];
                    k += 2;
                }

                out.push(sum);
            }
        }
    }

    Ok(out)
}

/// CDF 9/7 lifting predict step: `d[k] += coeff * (s[k] + s[k + 1])` with boundary handling.
fn cdf97_predict(s: &[f64], d: &mut [f64], coeff: f64, mode: BoundaryMode) {
    let ns = s.len();

    for (k, dk) in d.iter_mut().enumerate() {
        let s_left = s[k];
        let s_right = if k + 1 < ns {
            s[k + 1]
        } else {
            match mode {
                BoundaryMode::Symmetric => s[ns - 1],
                BoundaryMode::Periodic => s[0],
                BoundaryMode::Zero => 0.0,
            }
        };

        *dk += coeff * (s_left + s_right);
    }
}

/// CDF 9/7 lifting update step: `s[k] += coeff * (d[k - 1] + d[k])` with boundary handling.
fn cdf97_update(s: &mut [f64], d: &[f64], coeff: f64, mode: BoundaryMode) {
    let nd = d.len();

    if nd == 0 {
        return;
    }

    for (k, sk) in s.iter_mut().enumerate() {
        let d_left = if k > 0 {
            d[k - 1]
        } else {
            match mode {
                BoundaryMode::Symmetric => d[0],
                BoundaryMode::Periodic => d[nd - 1],
                BoundaryMode::Zero => 0.0,
            }
        };

        let d_right = if k < nd {
            d[k]
        } else {
            match mode {
                BoundaryMode::Symmetric => d[nd - 1],
                BoundaryMode::Periodic => d[0],
                BoundaryMode::Zero => 0.0,
            }
        };

        *sk += coeff * (d_left + d_right);
    }
}

/// Single-level 1D forward CDF 9/7 transform via Sweldens' 4-step lifting scheme.
fn dwt_1d_cdf97_f64(x: &[f64], mode: BoundaryMode) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let ns = n.div_ceil(2);
    let nd = n / 2;

    let mut s = Vec::with_capacity(ns);
    let mut d = Vec::with_capacity(nd);

    for k in 0..nd {
        s.push(x[2 * k]);
        d.push(x[2 * k + 1]);
    }

    if ns > nd {
        s.push(x[n - 1]);
    }

    cdf97_predict(&s, &mut d, CDF97_ALPHA, mode);
    cdf97_update(&mut s, &d, CDF97_BETA, mode);
    cdf97_predict(&s, &mut d, CDF97_GAMMA, mode);
    cdf97_update(&mut s, &d, CDF97_DELTA, mode);

    for sk in &mut s {
        *sk *= CDF97_ZETA;
    }

    for dk in &mut d {
        *dk *= CDF97_INV_ZETA;
    }

    (s, d)
}

/// Single-level 1D inverse CDF 9/7 transform via reversed Sweldens lifting steps.
fn idwt_1d_cdf97_f64(
    approx: &[f64],
    detail: &[f64],
    signal_len: usize,
    mode: BoundaryMode,
) -> Result<Vec<f64>, SpectralError> {
    let expected_ns = signal_len.div_ceil(2);
    let expected_nd = signal_len / 2;

    if approx.len() != expected_ns {
        return Err(SpectralError::LengthMismatch {
            expected: expected_ns,
            actual: approx.len(),
        });
    }

    if detail.len() != expected_nd {
        return Err(SpectralError::LengthMismatch {
            expected: expected_nd,
            actual: detail.len(),
        });
    }

    let mut s: Vec<f64> = approx.iter().map(|&v| v * CDF97_INV_ZETA).collect();
    let mut d: Vec<f64> = detail.iter().map(|&v| v * CDF97_ZETA).collect();

    cdf97_update(&mut s, &d, -CDF97_DELTA, mode);
    cdf97_predict(&s, &mut d, -CDF97_GAMMA, mode);
    cdf97_update(&mut s, &d, -CDF97_BETA, mode);
    cdf97_predict(&s, &mut d, -CDF97_ALPHA, mode);

    let mut out = Vec::with_capacity(signal_len);

    for k in 0..expected_nd {
        out.push(s[k]);
        out.push(d[k]);
    }

    if expected_ns > expected_nd {
        out.push(s[expected_ns - 1]);
    }

    Ok(out)
}

/// Dispatch single-level 1D forward DWT in `f64`.
fn dwt_1d_f64(
    x: &[f64],
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<(Vec<f64>, Vec<f64>), SpectralError> {
    if x.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "dwt_1d requires a non-empty input signal".into(),
        });
    }

    match resolve_ortho_filter(family)? {
        Some(h) => Ok(dwt_1d_ortho_f64(x, h, mode)),
        None => Ok(dwt_1d_cdf97_f64(x, mode)),
    }
}

/// Dispatch single-level 1D inverse DWT in `f64`.
fn idwt_1d_f64(
    approx: &[f64],
    detail: &[f64],
    signal_len: usize,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<f64>, SpectralError> {
    if signal_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "idwt_1d requires signal_len >= 1".into(),
        });
    }

    match resolve_ortho_filter(family)? {
        Some(h) => idwt_1d_ortho_f64(approx, detail, signal_len, h, mode),
        None => idwt_1d_cdf97_f64(approx, detail, signal_len, mode),
    }
}

/// Compute a single-level 1D Discrete Wavelet Transform of `signal`.
///
/// Supports orthogonal families (`Haar`, `Daubechies(1..=20)`, `Symlet(2..=10)`,
/// `Coiflet(1..=5)`) and the biorthogonal CDF 9/7 lifting wavelet (`BiorCdf97`) with
/// exact inverse reconstruction via [`idwt_1d`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or the wavelet family
/// order is out of its supported range.
pub fn dwt_1d<F: Float>(
    signal: &[F],
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Dwt1D<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "dwt_1d requires a non-empty input signal".into(),
        });
    }

    let x64: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let (approx64, detail64) = dwt_1d_f64(&x64, family, mode)?;

    Ok(Dwt1D {
        approx: approx64.into_iter().map(F::from_f64).collect(),
        detail: detail64.into_iter().map(F::from_f64).collect(),
        signal_len: signal.len(),
    })
}

/// Reconstruct a 1D signal from single-level [`Dwt1D`] approximation and detail coefficients.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dwt.signal_len == 0` or the wavelet family
/// order is out of range, or [`SpectralError::LengthMismatch`] if `dwt.approx` or `dwt.detail`
/// does not match the expected subband length for `dwt.signal_len`, `family`, and `mode`.
pub fn idwt_1d<F: Float>(
    dwt: &Dwt1D<F>,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<F>, SpectralError> {
    let approx64: Vec<f64> = dwt.approx.iter().map(|v| v.to_f64()).collect();
    let detail64: Vec<f64> = dwt.detail.iter().map(|v| v.to_f64()).collect();

    let rec64 = idwt_1d_f64(&approx64, &detail64, dwt.signal_len, family, mode)?;

    Ok(rec64.into_iter().map(F::from_f64).collect())
}

/// Compute a multi-level 1D Discrete Wavelet Transform decomposition of `signal`.
///
/// Detail bands are stored from finest (`details[0]`, level 1) to coarsest
/// (`details[levels - 1]`), paired with the coarsest approximation in `approx`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `levels == 0`, or the
/// wavelet family order is out of its supported range.
pub fn wavedec_1d<F: Float>(
    signal: &[F],
    family: WaveletFamily,
    mode: BoundaryMode,
    levels: usize,
) -> Result<Wavedec1D<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "wavedec_1d requires a non-empty input signal".into(),
        });
    }

    if levels == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "wavedec_1d requires levels >= 1".into(),
        });
    }

    // Validate wavelet family upfront before allocating level buffers.
    let _ = resolve_ortho_filter(family)?;

    let mut cur: Vec<f64> = signal.iter().map(|v| v.to_f64()).collect();
    let mut details = Vec::with_capacity(levels);
    let mut level_lens = Vec::with_capacity(levels);

    for _ in 0..levels {
        level_lens.push(cur.len());

        let (approx, detail) = dwt_1d_f64(&cur, family, mode)?;
        details.push(detail.into_iter().map(F::from_f64).collect());
        cur = approx;
    }

    Ok(Wavedec1D {
        approx: cur.into_iter().map(F::from_f64).collect(),
        details,
        level_lens,
    })
}

/// Reconstruct a 1D signal from a multi-level [`Wavedec1D`] decomposition.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dec.details` is empty, any recorded level
/// length is zero, or the wavelet family order is out of range, or
/// [`SpectralError::LengthMismatch`] if `dec.details.len() != dec.level_lens.len()` or any
/// subband length is inconsistent with its target level length.
pub fn waverec_1d<F: Float>(
    dec: &Wavedec1D<F>,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<F>, SpectralError> {
    if dec.details.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "waverec_1d requires at least one decomposition level".into(),
        });
    }

    if dec.details.len() != dec.level_lens.len() {
        return Err(SpectralError::LengthMismatch {
            expected: dec.details.len(),
            actual: dec.level_lens.len(),
        });
    }

    let _ = resolve_ortho_filter(family)?;

    let mut cur: Vec<f64> = dec.approx.iter().map(|v| v.to_f64()).collect();

    for level in (0..dec.details.len()).rev() {
        let detail64: Vec<f64> = dec.details[level].iter().map(|v| v.to_f64()).collect();
        cur = idwt_1d_f64(&cur, &detail64, dec.level_lens[level], family, mode)?;
    }

    Ok(cur.into_iter().map(F::from_f64).collect())
}

/// Pair of `(padded_shape, subband_shape)` for a 2D separable DWT.
type Dwt2DShapes = ((usize, usize), (usize, usize));

/// Effective padded 2D dimensions and subband shape for a 2D separable DWT.
fn dwt_2d_shapes(
    input_shape: (usize, usize),
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Dwt2DShapes, SpectralError> {
    let (rows, cols) = input_shape;

    if rows == 0 || cols == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "2D DWT requires non-zero rows and cols".into(),
        });
    }

    match resolve_ortho_filter(family)? {
        Some(h) => {
            let sub_rows = ortho_subband_len(rows, h.len(), mode);
            let sub_cols = ortho_subband_len(cols, h.len(), mode);
            Ok(((rows, cols), (sub_rows, sub_cols)))
        }
        None => {
            // Pad odd dimensions by 1 sample so all four CDF 9/7 subbands share one shape.
            let rows_eff = if rows.is_multiple_of(2) {
                rows
            } else {
                rows + 1
            };
            let cols_eff = if cols.is_multiple_of(2) {
                cols
            } else {
                cols + 1
            };

            Ok(((rows_eff, cols_eff), (rows_eff / 2, cols_eff / 2)))
        }
    }
}

/// Compute a single-level 2D separable Discrete Wavelet Transform of a row-major `image`.
///
/// The transform applies a 1D DWT along every row (axis 1) followed by a 1D DWT along every
/// column (axis 0), yielding four equal-shaped subbands (`ll`, `lh`, `hl`, `hh`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if either dimension in `shape` is zero, the
/// image size overflows `usize`, or the wavelet family order is out of range, or
/// [`SpectralError::LengthMismatch`] if `image.len() != shape.0 * shape.1`.
pub fn dwt_2d<F: Float>(
    image: &[F],
    shape: (usize, usize),
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Dwt2D<F>, SpectralError> {
    let (rows, cols) = shape;
    let ((rows_eff, cols_eff), (sub_rows, sub_cols)) = dwt_2d_shapes(shape, family, mode)?;

    let expected_len = rows
        .checked_mul(cols)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D DWT image dimensions overflow usize".into(),
        })?;

    if image.len() != expected_len {
        return Err(SpectralError::LengthMismatch {
            expected: expected_len,
            actual: image.len(),
        });
    }

    let mut row_lo = vec![0.0_f64; rows_eff * sub_cols];
    let mut row_hi = vec![0.0_f64; rows_eff * sub_cols];
    let mut row_buf = vec![0.0_f64; cols_eff];

    for r in 0..rows {
        let src = &image[r * cols..(r + 1) * cols];

        for (dst, &v) in row_buf.iter_mut().zip(src.iter()) {
            *dst = v.to_f64();
        }

        if cols_eff > cols {
            row_buf[cols] = match mode {
                BoundaryMode::Zero => 0.0,
                BoundaryMode::Symmetric | BoundaryMode::Periodic => row_buf[cols - 1],
            };
        }

        let (lo, hi) = dwt_1d_f64(&row_buf, family, mode)?;
        row_lo[r * sub_cols..(r + 1) * sub_cols].copy_from_slice(&lo);
        row_hi[r * sub_cols..(r + 1) * sub_cols].copy_from_slice(&hi);
    }

    if rows_eff > rows {
        let last_off = (rows - 1) * sub_cols;
        let pad_off = rows * sub_cols;

        match mode {
            BoundaryMode::Zero => {}
            BoundaryMode::Symmetric | BoundaryMode::Periodic => {
                row_lo.copy_within(last_off..last_off + sub_cols, pad_off);
                row_hi.copy_within(last_off..last_off + sub_cols, pad_off);
            }
        }
    }

    let sub_len = sub_rows * sub_cols;
    let mut ll = vec![0.0_f64; sub_len];
    let mut lh = vec![0.0_f64; sub_len];
    let mut hl = vec![0.0_f64; sub_len];
    let mut hh = vec![0.0_f64; sub_len];
    let mut col_buf = vec![0.0_f64; rows_eff];

    for c in 0..sub_cols {
        for (r, slot) in col_buf.iter_mut().enumerate() {
            *slot = row_lo[r * sub_cols + c];
        }

        let (c_ll, c_hl) = dwt_1d_f64(&col_buf, family, mode)?;

        for (r, (&lo_v, &hi_v)) in c_ll.iter().zip(c_hl.iter()).enumerate() {
            ll[r * sub_cols + c] = lo_v;
            hl[r * sub_cols + c] = hi_v;
        }

        for (r, slot) in col_buf.iter_mut().enumerate() {
            *slot = row_hi[r * sub_cols + c];
        }

        let (c_lh, c_hh) = dwt_1d_f64(&col_buf, family, mode)?;

        for (r, (&lo_v, &hi_v)) in c_lh.iter().zip(c_hh.iter()).enumerate() {
            lh[r * sub_cols + c] = lo_v;
            hh[r * sub_cols + c] = hi_v;
        }
    }

    Ok(Dwt2D {
        ll: ll.into_iter().map(F::from_f64).collect(),
        lh: lh.into_iter().map(F::from_f64).collect(),
        hl: hl.into_iter().map(F::from_f64).collect(),
        hh: hh.into_iter().map(F::from_f64).collect(),
        subband_shape: (sub_rows, sub_cols),
        input_shape: shape,
    })
}

/// Reconstruct a row-major 2D image from a single-level [`Dwt2D`] decomposition.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `dwt.input_shape` has a zero dimension,
/// `dwt.subband_shape` does not match the expected shape for `dwt.input_shape`, `family`, and
/// `mode`, or the wavelet family order is out of range, or [`SpectralError::LengthMismatch`]
/// if any of `ll`, `lh`, `hl`, or `hh` does not match `subband_shape.0 * subband_shape.1`.
pub fn idwt_2d<F: Float>(
    dwt: &Dwt2D<F>,
    family: WaveletFamily,
    mode: BoundaryMode,
) -> Result<Vec<F>, SpectralError> {
    let (rows, cols) = dwt.input_shape;
    let ((rows_eff, cols_eff), expected_sub) = dwt_2d_shapes(dwt.input_shape, family, mode)?;

    if dwt.subband_shape != expected_sub {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "expected 2D DWT subband_shape {expected_sub:?}, got {:?}",
                dwt.subband_shape
            ),
        });
    }

    let (sub_rows, sub_cols) = expected_sub;
    let expected_sub_len = sub_rows * sub_cols;

    for band_len in [dwt.ll.len(), dwt.lh.len(), dwt.hl.len(), dwt.hh.len()] {
        if band_len != expected_sub_len {
            return Err(SpectralError::LengthMismatch {
                expected: expected_sub_len,
                actual: band_len,
            });
        }
    }

    let mut row_lo = vec![0.0_f64; rows_eff * sub_cols];
    let mut row_hi = vec![0.0_f64; rows_eff * sub_cols];
    let mut col_a = vec![0.0_f64; sub_rows];
    let mut col_d = vec![0.0_f64; sub_rows];

    for c in 0..sub_cols {
        for (r, (dst_a, dst_d)) in col_a.iter_mut().zip(col_d.iter_mut()).enumerate() {
            *dst_a = dwt.ll[r * sub_cols + c].to_f64();
            *dst_d = dwt.hl[r * sub_cols + c].to_f64();
        }

        let rec_lo = idwt_1d_f64(&col_a, &col_d, rows_eff, family, mode)?;

        for (r, &v) in rec_lo.iter().enumerate() {
            row_lo[r * sub_cols + c] = v;
        }

        for (r, (dst_a, dst_d)) in col_a.iter_mut().zip(col_d.iter_mut()).enumerate() {
            *dst_a = dwt.lh[r * sub_cols + c].to_f64();
            *dst_d = dwt.hh[r * sub_cols + c].to_f64();
        }

        let rec_hi = idwt_1d_f64(&col_a, &col_d, rows_eff, family, mode)?;

        for (r, &v) in rec_hi.iter().enumerate() {
            row_hi[r * sub_cols + c] = v;
        }
    }

    let mut out = Vec::with_capacity(rows * cols);

    for r in 0..rows {
        let lo = &row_lo[r * sub_cols..(r + 1) * sub_cols];
        let hi = &row_hi[r * sub_cols..(r + 1) * sub_cols];
        let rec_row = idwt_1d_f64(lo, hi, cols_eff, family, mode)?;

        for &v in &rec_row[..cols] {
            out.push(F::from_f64(v));
        }
    }

    Ok(out)
}
