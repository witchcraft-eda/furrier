//! Higher-Order Spectra (`Bispectrum`/`Bicoherence`, `Trispectrum`/`Tricoherence`) and
//! nonlinear RF Power Amplifier (`PA`) behavioral modeling (`GMP`, `Volterra`, and Indirect
//! Learning Architecture `DPD`) in `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`.
//!
//! - [`bispectrum`] / [`bispectrum_ensemble`]: Direct segment-averaged bispectrum and Kim–Powers
//!   normalized squared bicoherence $b^2(f_1, f_2) \in [0, 1]$ for isolating quadratic
//!   phase-coupled tones from uncoupled broadband noise or independent spurs.
//! - [`trispectrum_query`] / [`trispectrum_query_ensemble`] / [`trispectrum_slice`]: Fourth-order
//!   cumulant/moment spectra and normalized tricoherence $t^2(f_1, f_2, f_3) \in [0, 1]$,
//!   supporting signed bin queries for both sum-frequency ($f_1 + f_2 + f_3$) and RF cubic
//!   intermodulation ($2 f_1 - f_2$ `IMD3`) phase coupling.
//! - [`GmpModel`] / [`extract_dpd_ila`]: Morgan Generalized Memory Polynomial (`GMP`) complex
//!   baseband PA behavioral modeling via column-scaled complex Householder QR least squares,
//!   zero-allocation [`GmpModel::apply_into`], and Indirect Learning Architecture (`ILA`) Digital
//!   Pre-Distortion (`DPD`) extraction.
//! - [`VolterraModel`]: Truncated 1st + 3rd-order symmetric baseband Volterra series behavioral
//!   extractor and evaluator.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{FftWorkspace, RfftPlan};

use crate::SpectralError;
use crate::psd::Detrend;
use crate::window::{Window, WindowCoefficients, WindowSymmetry};

// ============================================================================
// Higher-Order Spectra: Bispectrum & Bicoherence
// ============================================================================

/// Configuration for [`bispectrum`], [`bispectrum_ensemble`], [`trispectrum_query`], and
/// [`trispectrum_slice`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HigherOrderOptions {
    /// Segment FFT length `N >= 4`.
    pub segment_len: usize,

    /// Overlap between consecutive segments (`0 <= overlap < segment_len`, ignored for
    /// single-segment ensemble trials).
    pub overlap: usize,

    /// Analysis window applied to each segment (periodic symmetry; default [`Window::Hann`]).
    pub window: Window,

    /// Per-segment detrending mode (default [`Detrend::Constant`]).
    pub detrend: Detrend,

    /// Highest frequency bin index `<= segment_len / 2` evaluated in 2D grids (`None` uses
    /// `segment_len / 2`).
    pub max_bin: Option<usize>,

    /// Denominator floor preventing `0 / 0` NaNs on silent bins (default `1e-30`).
    pub eps: f64,
}

impl HigherOrderOptions {
    /// Construct defaults for segment length `segment_len`: 50% overlap, Hann window, constant
    /// detrend, full Nyquist principal domain, and `eps = 1e-30`.
    #[must_use]
    pub const fn new(segment_len: usize) -> Self {
        Self {
            segment_len,
            overlap: segment_len / 2,
            window: Window::Hann,
            detrend: Detrend::Constant,
            max_bin: None,
            eps: 1e-30,
        }
    }

    /// Set overlap between consecutive segments in samples (`< segment_len`).
    #[must_use]
    #[inline]
    pub const fn with_overlap(mut self, overlap: usize) -> Self {
        self.overlap = overlap;
        self
    }

    /// Set the segment analysis window.
    #[must_use]
    #[inline]
    pub const fn with_window(mut self, window: Window) -> Self {
        self.window = window;
        self
    }

    /// Set per-segment detrending mode.
    #[must_use]
    #[inline]
    pub const fn with_detrend(mut self, detrend: Detrend) -> Self {
        self.detrend = detrend;
        self
    }

    /// Cap the highest frequency bin evaluated on 2D bispectrum/trispectrum grids.
    #[must_use]
    #[inline]
    pub const fn with_max_bin(mut self, max_bin: usize) -> Self {
        self.max_bin = Some(max_bin);
        self
    }

    /// Override the denominator stability floor `eps > 0`.
    #[must_use]
    #[inline]
    pub const fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }
}

/// Direct bispectrum and Kim–Powers normalized squared bicoherence report.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BispectrumReport<F: Float> {
    /// Frequency axis in Hz (`0..grid_dim`).
    pub freqs_hz: Vec<F>,

    /// Grid side length (`max_bin + 1`).
    pub grid_dim: usize,

    /// Complex bispectrum `B(k1, k2)` stored row-major (`grid_dim * grid_dim`), populated
    /// symmetrically for all `(k1, k2)` with `k1 + k2 <= nyquist_bin`.
    pub bispectrum: Vec<Complex<F>>,

    /// Kim–Powers squared bicoherence `b^2(k1, k2) ∈ [0, 1]` stored row-major
    /// (`grid_dim * grid_dim`).
    pub bicoherence_sq: Vec<F>,

    /// Number of segments averaged.
    pub num_segments: usize,
}

impl<F: Float> BispectrumReport<F> {
    /// Look up the complex bispectrum value `B(k1, k2)` if within bounds.
    #[must_use]
    #[inline]
    pub fn get_bispectrum(&self, k1: usize, k2: usize) -> Option<Complex<F>> {
        if k1 < self.grid_dim && k2 < self.grid_dim {
            Some(self.bispectrum[k1 * self.grid_dim + k2])
        } else {
            None
        }
    }

    /// Look up the squared bicoherence `b^2(k1, k2) ∈ [0, 1]` if within bounds.
    #[must_use]
    #[inline]
    pub fn get_bicoherence_sq(&self, k1: usize, k2: usize) -> Option<F> {
        if k1 < self.grid_dim && k2 < self.grid_dim {
            Some(self.bicoherence_sq[k1 * self.grid_dim + k2])
        } else {
            None
        }
    }

    /// Return the strongest non-DC `(k1, k2, b2)` peak inside the principal domain
    /// `1 <= k2 <= k1` with `k1 + k2 < grid_dim`.
    #[must_use]
    pub fn peak_bicoherence(&self) -> Option<(usize, usize, F)> {
        let mut best: Option<(usize, usize, f64)> = None;

        for k1 in 1..self.grid_dim {
            for k2 in 1..=k1 {
                if k1 + k2 >= self.grid_dim {
                    break;
                }

                let val = self.bicoherence_sq[k1 * self.grid_dim + k2].to_f64();

                if best.is_none_or(|(_, _, prev)| val > prev) {
                    best = Some((k1, k2, val));
                }
            }
        }

        best.map(|(k1, k2, val)| (k1, k2, F::from_f64(val)))
    }
}

/// Signed frequency-bin triple `(k1, k2, k3)` queried in [`trispectrum_query`].
///
/// Positive indices select `X[k]`; negative indices select the conjugate spectrum
/// `X[-k] = conj(X[|k|])`. For example, `TrispectrumQuery::imd3(k1, k2)` queries
/// `(k1, k1, -k2)` whose fourth bin is `k4 = 2 * k1 - k2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrispectrumQuery {
    /// First signed bin index.
    pub k1: isize,

    /// Second signed bin index.
    pub k2: isize,

    /// Third signed bin index.
    pub k3: isize,
}

impl TrispectrumQuery {
    /// Construct a sum-frequency trispectrum query `(k1, k2, k3)` with `k4 = k1 + k2 + k3`.
    #[must_use]
    #[inline]
    pub const fn sum(k1: usize, k2: usize, k3: usize) -> Self {
        Self {
            k1: k1 as isize,
            k2: k2 as isize,
            k3: k3 as isize,
        }
    }

    /// Construct a cubic RF `IMD3` query `(k1, k1, -k2)` targeting `k4 = 2 * k1 - k2`.
    #[must_use]
    #[inline]
    pub const fn imd3(k1: usize, k2: usize) -> Self {
        Self {
            k1: k1 as isize,
            k2: k1 as isize,
            k3: -(k2 as isize),
        }
    }

    /// Fourth coupled bin index `k4 = k1 + k2 + k3`.
    #[must_use]
    #[inline]
    pub const fn k4(self) -> isize {
        self.k1 + self.k2 + self.k3
    }
}

/// Evaluated trispectrum and normalized squared tricoherence at one [`TrispectrumQuery`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrispectrumPoint<F: Float> {
    /// Queried signed frequency triple.
    pub query: TrispectrumQuery,

    /// Coupled fourth bin `k4 = k1 + k2 + k3`.
    pub k4: isize,

    /// Signed bin frequencies `[f1, f2, f3, f4]` in Hz.
    pub freqs_hz: [f64; 4],

    /// Complex trispectrum estimate `T(k1, k2, k3)`.
    pub trispectrum: Complex<F>,

    /// Normalized squared tricoherence `t^2 ∈ [0, 1]`.
    pub tricoherence_sq: F,

    /// Number of segments averaged.
    pub num_segments: usize,
}

/// 2D `(k1, k2)` slice of the trispectrum at a fixed third signed bin `k3`.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrispectrumSliceReport<F: Float> {
    /// Frequency axis in Hz (`0..grid_dim`).
    pub freqs_hz: Vec<F>,

    /// Fixed third bin index `k3`.
    pub k3: isize,

    /// Fixed third frequency in Hz.
    pub f3_hz: f64,

    /// Grid side length (`max_bin + 1`).
    pub grid_dim: usize,

    /// Complex trispectrum slice `T(k1, k2, k3)` stored row-major (`grid_dim * grid_dim`).
    pub trispectrum: Vec<Complex<F>>,

    /// Squared tricoherence slice `t^2(k1, k2, k3) ∈ [0, 1]` stored row-major
    /// (`grid_dim * grid_dim`).
    pub tricoherence_sq: Vec<F>,

    /// Number of segments averaged.
    pub num_segments: usize,
}

fn validate_hos_options(
    opts: &HigherOrderOptions,
    sample_rate_hz: f64,
) -> Result<(usize, usize), SpectralError> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!("sample_rate_hz must be finite and positive, got {sample_rate_hz}"),
        });
    }

    if opts.segment_len < 4 {
        return Err(SpectralError::InvalidParameter {
            message: format!("segment_len must be >= 4, got {}", opts.segment_len),
        });
    }

    if opts.overlap >= opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "overlap ({}) must be strictly less than segment_len ({})",
                opts.overlap, opts.segment_len
            ),
        });
    }

    if !opts.eps.is_finite() || opts.eps <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!("eps must be finite and positive, got {}", opts.eps),
        });
    }

    let nyquist = opts.segment_len / 2;
    let max_bin = opts.max_bin.unwrap_or(nyquist);

    if max_bin > nyquist {
        return Err(SpectralError::InvalidParameter {
            message: format!("max_bin ({max_bin}) exceeds Nyquist bin ({nyquist})"),
        });
    }

    Ok((nyquist, max_bin))
}

fn prepare_windowed_segment<F: Float>(
    seg: &[F],
    win: &[F],
    detrend: Detrend,
    out: &mut [F],
) -> Result<(), SpectralError> {
    let n = seg.len();

    for &x in seg {
        if !x.to_f64().is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "higher-order spectrum input contains non-finite samples".into(),
            });
        }
    }

    match detrend {
        Detrend::None => {
            for i in 0..n {
                out[i] = seg[i] * win[i];
            }
        }
        Detrend::Constant => {
            let mean = seg.iter().map(|v| v.to_f64()).sum::<f64>() / (n as f64);

            for i in 0..n {
                out[i] = F::from_f64(seg[i].to_f64() - mean) * win[i];
            }
        }
        Detrend::Linear => {
            let nf = n as f64;
            let mean_x = 0.5 * (nf - 1.0);
            let mean_y = seg.iter().map(|v| v.to_f64()).sum::<f64>() / nf;
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;

            for (i, &val) in seg.iter().enumerate() {
                let dx = (i as f64) - mean_x;
                num += dx * (val.to_f64() - mean_y);
                den += dx * dx;
            }

            let slope = if den > 0.0 { num / den } else { 0.0 };

            for i in 0..n {
                let trend = mean_y + slope * ((i as f64) - mean_x);
                out[i] = F::from_f64(seg[i].to_f64() - trend) * win[i];
            }
        }
    }

    Ok(())
}

#[inline]
fn lookup_signed_rfft<F: Float>(spec: &[Complex<F>], k: isize) -> Complex<f64> {
    if k >= 0 {
        let c = spec[k as usize];
        Complex::new(c.re.to_f64(), c.im.to_f64())
    } else {
        let c = spec[(-k) as usize];
        Complex::new(c.re.to_f64(), -c.im.to_f64())
    }
}

fn compute_bispectrum_from_segments<'a, F, I>(
    segments: I,
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<BispectrumReport<F>, SpectralError>
where
    F: Float + 'a,
    I: IntoIterator<Item = &'a [F]>,
{
    let (nyquist, max_bin) = validate_hos_options(opts, sample_rate_hz)?;
    let n = opts.segment_len;
    let grid_dim = max_bin + 1;

    let win = WindowCoefficients::<F>::generate(opts.window, n, WindowSymmetry::Periodic)?;
    let win_slice = win.as_slice();
    let u3 = win_slice
        .iter()
        .map(|w| {
            let wf = w.to_f64();
            wf * wf * wf
        })
        .sum::<f64>();

    let rfft = RfftPlan::<F>::new(n)?;
    let mut ws = FftWorkspace::with_req(rfft.forward_scratch_req());
    let mut time_buf = vec![F::ZERO; n];
    let mut spec_buf = vec![Complex::new(F::ZERO, F::ZERO); rfft.spectrum_len()];

    let total_cells = grid_dim * grid_dim;
    let mut acc_re = vec![0.0_f64; total_cells];
    let mut acc_im = vec![0.0_f64; total_cells];
    let mut acc_p12 = vec![0.0_f64; total_cells];
    let mut acc_p3 = vec![0.0_f64; total_cells];
    let mut num_segments = 0_usize;

    for seg in segments {
        if seg.len() != n {
            return Err(SpectralError::LengthMismatch {
                expected: n,
                actual: seg.len(),
            });
        }

        prepare_windowed_segment(seg, win_slice, opts.detrend, &mut time_buf)?;
        rfft.forward_with(&time_buf, &mut spec_buf, &mut ws)?;
        num_segments += 1;

        for k1 in 0..grid_dim {
            let x1 = Complex::new(spec_buf[k1].re.to_f64(), spec_buf[k1].im.to_f64());

            for k2 in 0..=k1 {
                let k3 = k1 + k2;

                if k3 > nyquist {
                    break;
                }

                let x2 = Complex::new(spec_buf[k2].re.to_f64(), spec_buf[k2].im.to_f64());
                let x3 = Complex::new(spec_buf[k3].re.to_f64(), spec_buf[k3].im.to_f64());

                let p12 = x1 * x2;
                let tri = p12 * x3.conj();
                let idx = k1 * grid_dim + k2;

                acc_re[idx] += tri.re;
                acc_im[idx] += tri.im;
                acc_p12[idx] += p12.norm_sqr();
                acc_p3[idx] += x3.norm_sqr();
            }
        }
    }

    if num_segments == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "bispectrum requires at least one full segment".into(),
        });
    }

    let inv_norm = if u3.abs() > 1e-30 {
        1.0 / ((num_segments as f64) * u3)
    } else {
        1.0 / (num_segments as f64)
    };

    let mut bispectrum = vec![Complex::new(F::ZERO, F::ZERO); total_cells];
    let mut bicoherence_sq = vec![F::ZERO; total_cells];

    for k1 in 0..grid_dim {
        for k2 in 0..=k1 {
            if k1 + k2 > nyquist {
                break;
            }

            let idx = k1 * grid_dim + k2;
            let sym = k2 * grid_dim + k1;
            let b_val = Complex::new(
                F::from_f64(acc_re[idx] * inv_norm),
                F::from_f64(acc_im[idx] * inv_norm),
            );
            let num_sq = acc_re[idx] * acc_re[idx] + acc_im[idx] * acc_im[idx];
            let den = acc_p12[idx] * acc_p3[idx];
            let bic = if den > opts.eps {
                (num_sq / den).clamp(0.0, 1.0)
            } else {
                0.0
            };

            bispectrum[idx] = b_val;
            bispectrum[sym] = b_val;
            bicoherence_sq[idx] = F::from_f64(bic);
            bicoherence_sq[sym] = F::from_f64(bic);
        }
    }

    let df = sample_rate_hz / (n as f64);
    let freqs_hz = (0..grid_dim)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    Ok(BispectrumReport {
        freqs_hz,
        grid_dim,
        bispectrum,
        bicoherence_sq,
        num_segments,
    })
}

/// Estimate the direct bispectrum and Kim–Powers squared bicoherence $b^2(f_1, f_2)$ from a
/// single real waveform using overlapping windowed segments.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal.len() < opts.segment_len`,
/// `sample_rate_hz <= 0`, `opts` is invalid, or `signal` contains non-finite values.
pub fn bispectrum<F: Float>(
    signal: &[F],
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<BispectrumReport<F>, SpectralError> {
    if signal.len() < opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "signal length ({}) must be >= segment_len ({})",
                signal.len(),
                opts.segment_len
            ),
        });
    }

    let _ = validate_hos_options(opts, sample_rate_hz)?;
    let step = opts.segment_len - opts.overlap;
    let count = (signal.len() - opts.segment_len) / step + 1;
    let segments = (0..count).map(|m| {
        let start = m * step;
        &signal[start..start + opts.segment_len]
    });

    compute_bispectrum_from_segments(segments, sample_rate_hz, opts)
}

/// Estimate the direct bispectrum and Kim–Powers squared bicoherence across an ensemble of
/// independent real realizations (each slice of length `opts.segment_len`).
///
/// Ensemble averaging over randomized-phase trials cleanly rejects uncoupled sinusoids at
/// $f_1 + f_2$ in addition to broadband noise, isolating true quadratic phase coupling.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `realizations` is empty or options are invalid,
/// or [`SpectralError::LengthMismatch`] if any realization differs from `opts.segment_len`.
pub fn bispectrum_ensemble<F: Float, S: AsRef<[F]>>(
    realizations: &[S],
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<BispectrumReport<F>, SpectralError> {
    if realizations.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "bispectrum_ensemble requires at least one realization".into(),
        });
    }

    compute_bispectrum_from_segments(realizations.iter().map(AsRef::as_ref), sample_rate_hz, opts)
}

// ============================================================================
// Higher-Order Spectra: Trispectrum & Tricoherence
// ============================================================================

fn compute_trispectrum_queries<'a, F, I>(
    segments: I,
    queries: &[TrispectrumQuery],
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<Vec<TrispectrumPoint<F>>, SpectralError>
where
    F: Float + 'a,
    I: IntoIterator<Item = &'a [F]>,
{
    let (nyquist, _) = validate_hos_options(opts, sample_rate_hz)?;
    let n = opts.segment_len;
    let nyq_i = nyquist as isize;

    for (idx, q) in queries.iter().enumerate() {
        let k4 = q.k4();

        if q.k1.abs() > nyq_i || q.k2.abs() > nyq_i || q.k3.abs() > nyq_i || k4.abs() > nyq_i {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "trispectrum query[{idx}] = ({}, {}, {}, k4={k4}) exceeds Nyquist bin {nyquist}",
                    q.k1, q.k2, q.k3
                ),
            });
        }
    }

    let win = WindowCoefficients::<F>::generate(opts.window, n, WindowSymmetry::Periodic)?;
    let win_slice = win.as_slice();
    let u4 = win_slice
        .iter()
        .map(|w| {
            let wf = w.to_f64();
            let w2 = wf * wf;
            w2 * w2
        })
        .sum::<f64>();

    let rfft = RfftPlan::<F>::new(n)?;
    let mut ws = FftWorkspace::with_req(rfft.forward_scratch_req());
    let mut time_buf = vec![F::ZERO; n];
    let mut spec_buf = vec![Complex::new(F::ZERO, F::ZERO); rfft.spectrum_len()];

    let m_q = queries.len();
    let mut acc_re = vec![0.0_f64; m_q];
    let mut acc_im = vec![0.0_f64; m_q];
    let mut acc_p123 = vec![0.0_f64; m_q];
    let mut acc_p4 = vec![0.0_f64; m_q];
    let mut num_segments = 0_usize;

    for seg in segments {
        if seg.len() != n {
            return Err(SpectralError::LengthMismatch {
                expected: n,
                actual: seg.len(),
            });
        }

        prepare_windowed_segment(seg, win_slice, opts.detrend, &mut time_buf)?;
        rfft.forward_with(&time_buf, &mut spec_buf, &mut ws)?;
        num_segments += 1;

        for (qi, &q) in queries.iter().enumerate() {
            let x1 = lookup_signed_rfft(&spec_buf, q.k1);
            let x2 = lookup_signed_rfft(&spec_buf, q.k2);
            let x3 = lookup_signed_rfft(&spec_buf, q.k3);
            let x4 = lookup_signed_rfft(&spec_buf, q.k4());

            let p123 = x1 * x2 * x3;
            let quad = p123 * x4.conj();

            acc_re[qi] += quad.re;
            acc_im[qi] += quad.im;
            acc_p123[qi] += p123.norm_sqr();
            acc_p4[qi] += x4.norm_sqr();
        }
    }

    if num_segments == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "trispectrum requires at least one full segment".into(),
        });
    }

    let inv_norm = if u4.abs() > 1e-30 {
        1.0 / ((num_segments as f64) * u4)
    } else {
        1.0 / (num_segments as f64)
    };
    let df = sample_rate_hz / (n as f64);

    let mut out = Vec::with_capacity(m_q);

    for (qi, &q) in queries.iter().enumerate() {
        let k4 = q.k4();
        let num_sq = acc_re[qi] * acc_re[qi] + acc_im[qi] * acc_im[qi];
        let den = acc_p123[qi] * acc_p4[qi];
        let tric = if den > opts.eps {
            (num_sq / den).clamp(0.0, 1.0)
        } else {
            0.0
        };

        out.push(TrispectrumPoint {
            query: q,
            k4,
            freqs_hz: [
                (q.k1 as f64) * df,
                (q.k2 as f64) * df,
                (q.k3 as f64) * df,
                (k4 as f64) * df,
            ],
            trispectrum: Complex::new(
                F::from_f64(acc_re[qi] * inv_norm),
                F::from_f64(acc_im[qi] * inv_norm),
            ),
            tricoherence_sq: F::from_f64(tric),
            num_segments,
        });
    }

    Ok(out)
}

/// Evaluate the trispectrum and normalized squared tricoherence at explicit signed frequency
/// triples `queries` from a single real waveform.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if options or query bins exceed Nyquist, or
/// `signal.len() < opts.segment_len`.
pub fn trispectrum_query<F: Float>(
    signal: &[F],
    queries: &[TrispectrumQuery],
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<Vec<TrispectrumPoint<F>>, SpectralError> {
    if signal.len() < opts.segment_len {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "signal length ({}) must be >= segment_len ({})",
                signal.len(),
                opts.segment_len
            ),
        });
    }

    let _ = validate_hos_options(opts, sample_rate_hz)?;
    let step = opts.segment_len - opts.overlap;
    let count = (signal.len() - opts.segment_len) / step + 1;
    let segments = (0..count).map(|m| {
        let start = m * step;
        &signal[start..start + opts.segment_len]
    });

    compute_trispectrum_queries(segments, queries, sample_rate_hz, opts)
}

/// Evaluate the trispectrum and normalized squared tricoherence at explicit signed frequency
/// triples across an ensemble of independent real realizations.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `realizations` is empty or queries exceed
/// Nyquist, or [`SpectralError::LengthMismatch`] if any realization differs from
/// `opts.segment_len`.
pub fn trispectrum_query_ensemble<F: Float, S: AsRef<[F]>>(
    realizations: &[S],
    queries: &[TrispectrumQuery],
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<Vec<TrispectrumPoint<F>>, SpectralError> {
    if realizations.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "trispectrum_query_ensemble requires at least one realization".into(),
        });
    }

    compute_trispectrum_queries(
        realizations.iter().map(AsRef::as_ref),
        queries,
        sample_rate_hz,
        opts,
    )
}

/// Compute a 2D `(k1, k2)` trispectrum and tricoherence slice at a fixed third signed bin `k3`
/// across overlapping segments of `signal`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `|k3|` exceeds Nyquist, options are invalid,
/// or `signal.len() < opts.segment_len`.
pub fn trispectrum_slice<F: Float>(
    signal: &[F],
    k3: isize,
    sample_rate_hz: f64,
    opts: &HigherOrderOptions,
) -> Result<TrispectrumSliceReport<F>, SpectralError> {
    let (nyquist, max_bin) = validate_hos_options(opts, sample_rate_hz)?;
    let nyq_i = nyquist as isize;

    if k3.abs() > nyq_i {
        return Err(SpectralError::InvalidParameter {
            message: format!("k3 ({k3}) exceeds Nyquist bin ({nyquist})"),
        });
    }

    let grid_dim = max_bin + 1;
    let mut queries = Vec::new();
    let mut coords = Vec::new();

    for k1 in 0..grid_dim {
        for k2 in 0..=k1 {
            let k4 = (k1 as isize) + (k2 as isize) + k3;

            if k4.abs() <= nyq_i {
                queries.push(TrispectrumQuery {
                    k1: k1 as isize,
                    k2: k2 as isize,
                    k3,
                });
                coords.push((k1, k2));
            }
        }
    }

    let points = trispectrum_query(signal, &queries, sample_rate_hz, opts)?;
    let num_segments = points.first().map_or(0, |p| p.num_segments);
    let total_cells = grid_dim * grid_dim;
    let mut trispectrum = vec![Complex::new(F::ZERO, F::ZERO); total_cells];
    let mut tricoherence_sq = vec![F::ZERO; total_cells];

    for (pt, (k1, k2)) in points.into_iter().zip(coords) {
        let idx = k1 * grid_dim + k2;
        let sym = k2 * grid_dim + k1;
        trispectrum[idx] = pt.trispectrum;
        trispectrum[sym] = pt.trispectrum;
        tricoherence_sq[idx] = pt.tricoherence_sq;
        tricoherence_sq[sym] = pt.tricoherence_sq;
    }

    let df = sample_rate_hz / (opts.segment_len as f64);
    let freqs_hz = (0..grid_dim)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    Ok(TrispectrumSliceReport {
        freqs_hz,
        k3,
        f3_hz: (k3 as f64) * df,
        grid_dim,
        trispectrum,
        tricoherence_sq,
        num_segments,
    })
}

// ============================================================================
// Column-Scaled Complex Householder QR Least Squares Solver
// ============================================================================

/// Solve `min_c || A c - b ||_2^2 + ridge_lambda * || D c ||_2^2` where `cols[j]` holds column `j`
/// of `A ∈ C^{m × p}` and `D` normalizes each column to unit Euclidean norm.
pub(crate) fn solve_complex_ls_qr(
    cols: &[Vec<Complex<f64>>],
    rhs: &[Complex<f64>],
    ridge_lambda: f64,
) -> Result<Vec<Complex<f64>>, SpectralError> {
    let p = cols.len();
    let m = rhs.len();

    if p == 0 || m == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "complex least-squares solve requires non-empty matrix and RHS".into(),
        });
    }

    for col in cols {
        if col.len() != m {
            return Err(SpectralError::LengthMismatch {
                expected: m,
                actual: col.len(),
            });
        }
    }

    let use_ridge = ridge_lambda > 0.0;
    let rows = if use_ridge { m + p } else { m };
    let sqrt_lambda = if use_ridge { ridge_lambda.sqrt() } else { 0.0 };

    // Copy and column-normalize A into column-major augmented storage.
    let mut a = vec![vec![Complex::new(0.0, 0.0); rows]; p];
    let mut col_scales = vec![1.0_f64; p];

    for j in 0..p {
        let norm_sq: f64 = cols[j].iter().map(|c| c.norm_sqr()).sum();
        let scale = norm_sq.sqrt();
        col_scales[j] = scale;

        if scale > 1e-30 {
            let inv = 1.0 / scale;

            for i in 0..m {
                let c = cols[j][i];
                a[j][i] = Complex::new(c.re * inv, c.im * inv);
            }
        }

        if use_ridge {
            a[j][m + j] = Complex::new(sqrt_lambda, 0.0);
        }
    }

    let mut b = vec![Complex::new(0.0, 0.0); rows];
    b[..m].copy_from_slice(rhs);

    let mut r_diag = vec![Complex::new(0.0, 0.0); p];
    let mut v = vec![Complex::new(0.0, 0.0); rows];

    for j in 0..p {
        if j >= rows {
            break;
        }

        let mut col_norm_sq = 0.0_f64;

        for entry in &a[j][j..rows] {
            col_norm_sq += entry.norm_sqr();
        }

        let col_norm = col_norm_sq.sqrt();

        if col_norm <= 1e-30 {
            r_diag[j] = Complex::new(0.0, 0.0);
            continue;
        }

        let x0 = a[j][j];
        let x0_abs = x0.norm_sqr().sqrt();
        let alpha = if x0_abs > 1e-30 {
            Complex::new(-col_norm * x0.re / x0_abs, -col_norm * x0.im / x0_abs)
        } else {
            Complex::new(-col_norm, 0.0)
        };

        v[j] = x0 - alpha;
        v[(j + 1)..rows].copy_from_slice(&a[j][(j + 1)..rows]);

        let mut v_norm_sq = 0.0_f64;

        for vi in &v[j..rows] {
            v_norm_sq += vi.norm_sqr();
        }

        if v_norm_sq <= 1e-30 {
            r_diag[j] = alpha;
            continue;
        }

        let beta = 2.0 / v_norm_sq;
        r_diag[j] = alpha;

        // Apply reflection to trailing columns j+1..p.
        for col in a.iter_mut().take(p).skip(j + 1) {
            let mut dot = Complex::new(0.0, 0.0);

            for i in j..rows {
                dot += v[i].conj() * col[i];
            }

            let tau = Complex::new(dot.re * beta, dot.im * beta);

            for i in j..rows {
                col[i] -= tau * v[i];
            }
        }

        // Apply reflection to RHS vector b.
        let mut b_dot = Complex::new(0.0, 0.0);

        for i in j..rows {
            b_dot += v[i].conj() * b[i];
        }

        let b_tau = Complex::new(b_dot.re * beta, b_dot.im * beta);

        for i in j..rows {
            b[i] -= b_tau * v[i];
        }
    }

    let max_diag = r_diag
        .iter()
        .map(|d| d.norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    let diag_tol = max_diag * 1e-14;

    let mut coeff_scaled = vec![Complex::new(0.0, 0.0); p];

    for j in (0..p).rev() {
        let diag = r_diag[j];
        let diag_mag_sq = diag.norm_sqr();

        if diag_mag_sq.sqrt() <= diag_tol {
            coeff_scaled[j] = Complex::new(0.0, 0.0);
            continue;
        }

        let mut sum = b[j];

        for k in (j + 1)..p {
            sum -= a[k][j] * coeff_scaled[k];
        }

        // Complex division sum / diag.
        coeff_scaled[j] = Complex::new(
            (sum.re * diag.re + sum.im * diag.im) / diag_mag_sq,
            (sum.im * diag.re - sum.re * diag.im) / diag_mag_sq,
        );
    }

    let mut coeffs = Vec::with_capacity(p);

    for j in 0..p {
        if col_scales[j] > 1e-30 {
            let inv = 1.0 / col_scales[j];
            coeffs.push(Complex::new(
                coeff_scaled[j].re * inv,
                coeff_scaled[j].im * inv,
            ));
        } else {
            coeffs.push(Complex::new(0.0, 0.0));
        }
    }

    Ok(coeffs)
}

/// Compute Normalized Mean-Square Error (`NMSE`) in dB between `predicted` and `reference`
/// complex baseband envelopes: $10 \log_{10}(\|y - \hat{y}\|_2^2 / \|y\|_2^2)$.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if slices differ in length, or
/// [`SpectralError::InvalidParameter`] if slices are empty, contain non-finite samples, or
/// `reference` has zero power.
pub fn nmse_db<F: Float>(
    predicted: &[Complex<F>],
    reference: &[Complex<F>],
) -> Result<f64, SpectralError> {
    if predicted.len() != reference.len() {
        return Err(SpectralError::LengthMismatch {
            expected: reference.len(),
            actual: predicted.len(),
        });
    }

    if predicted.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "nmse_db requires non-empty slices".into(),
        });
    }

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&p, &r) in predicted.iter().zip(reference.iter()) {
        let pr = p.re.to_f64();
        let pi = p.im.to_f64();
        let rr = r.re.to_f64();
        let ri = r.im.to_f64();

        if !pr.is_finite() || !pi.is_finite() || !rr.is_finite() || !ri.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "nmse_db inputs must be finite".into(),
            });
        }

        let dr = pr - rr;
        let di = pi - ri;
        err_sq += dr * dr + di * di;
        ref_sq += rr * rr + ri * ri;
    }

    if ref_sq <= 1e-30 {
        return Err(SpectralError::InvalidParameter {
            message: "nmse_db reference waveform has zero power".into(),
        });
    }

    let ratio = (err_sq / ref_sq).max(1e-30);
    Ok(10.0 * ratio.log10())
}

// ============================================================================
// Generalized Memory Polynomial (GMP) & Indirect Learning DPD
// ============================================================================

/// Configuration for [`GmpModel::fit`] and [`extract_dpd_ila`] (Morgan et al., 2006).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpConfig {
    /// Maximum aligned polynomial nonlinearity order `K_a >= 1`.
    pub aligned_order: usize,

    /// Aligned memory depth `L_a >= 1` (`l = 0..L_a`).
    pub aligned_memory: usize,

    /// Maximum lagging cross-term order `K_b` (`0` disables lagging cross-terms).
    pub lagging_order: usize,

    /// Lagging cross-term signal memory depth `L_b`.
    pub lagging_memory: usize,

    /// Lagging envelope cross-delay depth `M_b` (`m = 1..=M_b`, evaluating `|x[n - l - m]|`).
    pub lagging_cross_depth: usize,

    /// Maximum leading cross-term order `K_c` (`0` disables leading cross-terms).
    pub leading_order: usize,

    /// Leading cross-term signal memory depth `L_c`.
    pub leading_memory: usize,

    /// Leading envelope cross-lead depth `M_c` (`m = 1..=M_c`, evaluating `|x[n - l + m]|`).
    pub leading_cross_depth: usize,

    /// When `true`, include only odd polynomial orders `k = 1, 3, 5, ...` (default `false`,
    /// using all integer envelope orders `k = 1, 2, 3, ...` for tighter complex baseband PA fit).
    pub odd_orders_only: bool,

    /// Tikhonov ridge regularization parameter `>= 0.0` applied in column-normalized coordinates
    /// (default `1e-12`).
    pub ridge_lambda: f64,
}

impl GmpConfig {
    /// Create a memory-polynomial configuration with aligned order `order` and memory depth
    /// `memory` (no lagging/leading cross-terms).
    #[must_use]
    pub const fn memory_polynomial(order: usize, memory: usize) -> Self {
        Self {
            aligned_order: order,
            aligned_memory: memory,
            lagging_order: 0,
            lagging_memory: 0,
            lagging_cross_depth: 0,
            leading_order: 0,
            leading_memory: 0,
            leading_cross_depth: 0,
            odd_orders_only: false,
            ridge_lambda: 1e-12,
        }
    }

    /// Configure lagging envelope cross-terms `x[n - l] |x[n - l - m]|^(k - 1)`.
    #[must_use]
    #[inline]
    pub const fn with_lagging_cross(mut self, order: usize, memory: usize, depth: usize) -> Self {
        self.lagging_order = order;
        self.lagging_memory = memory;
        self.lagging_cross_depth = depth;
        self
    }

    /// Configure leading envelope cross-terms `x[n - l] |x[n - l + m]|^(k - 1)`.
    #[must_use]
    #[inline]
    pub const fn with_leading_cross(mut self, order: usize, memory: usize, depth: usize) -> Self {
        self.leading_order = order;
        self.leading_memory = memory;
        self.leading_cross_depth = depth;
        self
    }

    /// Restrict basis functions to odd polynomial orders (`1, 3, 5, ...`).
    #[must_use]
    #[inline]
    pub const fn with_odd_orders_only(mut self, odd_only: bool) -> Self {
        self.odd_orders_only = odd_only;
        self
    }

    /// Override Tikhonov ridge regularization strength (`>= 0.0`).
    #[must_use]
    #[inline]
    pub const fn with_ridge_lambda(mut self, ridge_lambda: f64) -> Self {
        self.ridge_lambda = ridge_lambda;
        self
    }
}

/// Single basis descriptor $x[n - \text{signal\_lag}] \, |x[n - \text{signal\_lag} - \text{envelope\_offset}]|^{\text{order} - 1}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpTerm {
    /// Polynomial order `k >= 1` (envelope exponent is `k - 1`).
    pub order: usize,

    /// Signal delay `l >= 0` (`x[n - l]`).
    pub signal_lag: usize,

    /// Signed offset relative to `signal_lag`: `0` aligned, `+m` lagging (`n - l - m`),
    /// `-m` leading (`n - l + m`).
    pub envelope_offset: isize,
}

/// Fitted Generalized Memory Polynomial (`GMP`) complex baseband RF PA / DPD behavioral model.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpModel<F: Float> {
    terms: Vec<GmpTerm>,
    coeffs: Vec<Complex<F>>,
    max_lag: usize,
    max_lead: usize,
}

/// Fit diagnostics returned by [`GmpModel::fit`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GmpFitReport<F: Float> {
    /// Fitted GMP behavioral model.
    pub model: GmpModel<F>,

    /// Training Normalized Mean-Square Error in dB over valid interior samples.
    pub train_nmse_db: f64,

    /// Number of valid interior training samples used in the least-squares regression.
    pub valid_samples: usize,
}

/// Result of Indirect Learning Architecture (`ILA`) Digital Pre-Distortion (`DPD`) extraction.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DpdReport<F: Float> {
    /// Extracted pre-distorter [`GmpModel`] mapping desired baseband input `x[n]` to pre-distorted
    /// PA drive `u[n]`.
    pub predistorter: GmpModel<F>,

    /// Target complex linear PA gain `G` used to normalize the post-distorter input `y[n] / G`.
    pub target_gain: Complex<F>,

    /// Post-distorter inversion fit NMSE in dB (`||PD(y / G) - x||^2 / ||x||^2`).
    pub inverse_nmse_db: f64,
}

fn build_gmp_terms(cfg: &GmpConfig) -> Result<(Vec<GmpTerm>, usize, usize), SpectralError> {
    if cfg.aligned_order == 0 || cfg.aligned_memory == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "GMP aligned_order and aligned_memory must both be >= 1".into(),
        });
    }

    if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "GMP ridge_lambda must be finite and >= 0, got {}",
                cfg.ridge_lambda
            ),
        });
    }

    let step = if cfg.odd_orders_only { 2 } else { 1 };
    let mut terms = Vec::new();
    let mut max_lag = 0_usize;
    let mut max_lead = 0_usize;

    let mut push_term = |order: usize, signal_lag: usize, envelope_offset: isize| {
        let env_lag = (signal_lag as isize) + envelope_offset;

        if env_lag >= 0 {
            max_lag = max_lag.max(signal_lag).max(env_lag as usize);
        } else {
            max_lag = max_lag.max(signal_lag);
            max_lead = max_lead.max((-env_lag) as usize);
        }

        terms.push(GmpTerm {
            order,
            signal_lag,
            envelope_offset,
        });
    };

    // 1. Aligned memory polynomial terms: x[n - l] |x[n - l]|^(k - 1).
    let mut k = 1_usize;

    while k <= cfg.aligned_order {
        for l in 0..cfg.aligned_memory {
            push_term(k, l, 0);
        }

        k += step;
    }

    // 2. Lagging envelope cross-terms: x[n - l] |x[n - l - m]|^(k - 1), k >= 2.
    if cfg.lagging_order >= 2 && cfg.lagging_memory > 0 && cfg.lagging_cross_depth > 0 {
        let mut kb = if cfg.odd_orders_only { 3 } else { 2 };

        while kb <= cfg.lagging_order {
            for l in 0..cfg.lagging_memory {
                for m in 1..=cfg.lagging_cross_depth {
                    push_term(kb, l, m as isize);
                }
            }

            kb += step;
        }
    }

    // 3. Leading envelope cross-terms: x[n - l] |x[n - l + m]|^(k - 1), k >= 2.
    if cfg.leading_order >= 2 && cfg.leading_memory > 0 && cfg.leading_cross_depth > 0 {
        let mut kc = if cfg.odd_orders_only { 3 } else { 2 };

        while kc <= cfg.leading_order {
            for l in 0..cfg.leading_memory {
                for m in 1..=cfg.leading_cross_depth {
                    push_term(kc, l, -(m as isize));
                }
            }

            kc += step;
        }
    }

    Ok((terms, max_lag, max_lead))
}

#[inline]
fn eval_gmp_basis_sample<F: Float>(input: &[Complex<F>], n: usize, term: GmpTerm) -> Complex<f64> {
    let sig_idx = (n as isize) - (term.signal_lag as isize);
    let env_idx = sig_idx - term.envelope_offset;
    let len = input.len() as isize;

    if sig_idx < 0 || sig_idx >= len || env_idx < 0 || env_idx >= len {
        return Complex::new(0.0, 0.0);
    }

    let x_sig = input[sig_idx as usize];
    let xr = x_sig.re.to_f64();
    let xi = x_sig.im.to_f64();

    if term.order == 1 {
        return Complex::new(xr, xi);
    }

    let x_env = input[env_idx as usize];
    let er = x_env.re.to_f64();
    let ei = x_env.im.to_f64();
    let mag_sq = er * er + ei * ei;
    let pow = term.order - 1;

    // Exact integer power of |x_env|^(k - 1) via mag_sq^(pow / 2) * (sqrt(mag_sq) if odd).
    let mut env_factor = 1.0_f64;
    let mut base = mag_sq;
    let mut exp = pow / 2;

    while exp > 0 {
        if (exp & 1) == 1 {
            env_factor *= base;
        }

        base *= base;
        exp >>= 1;
    }

    if (pow & 1) == 1 {
        env_factor *= mag_sq.sqrt();
    }

    Complex::new(xr * env_factor, xi * env_factor)
}

impl<F: Float> GmpModel<F> {
    /// Fit a [`GmpModel`] mapping complex baseband `input` to `output` using column-scaled
    /// complex Householder QR least squares.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != output.len()`, or
    /// [`SpectralError::InvalidParameter`] if configuration is invalid, waveforms contain
    /// non-finite samples, or too few valid interior samples exist to fit the model.
    pub fn fit(
        input: &[Complex<F>],
        output: &[Complex<F>],
        cfg: &GmpConfig,
    ) -> Result<GmpFitReport<F>, SpectralError> {
        if input.len() != output.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        let (terms, max_lag, max_lead) = build_gmp_terms(cfg)?;

        if input.len() <= max_lag + max_lead {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "GMP fit requires > {} samples for configured memory/lead, got {}",
                    max_lag + max_lead,
                    input.len()
                ),
            });
        }

        for (&x, &y) in input.iter().zip(output.iter()) {
            if !x.re.to_f64().is_finite()
                || !x.im.to_f64().is_finite()
                || !y.re.to_f64().is_finite()
                || !y.im.to_f64().is_finite()
            {
                return Err(SpectralError::InvalidParameter {
                    message: "GMP fit inputs must be finite".into(),
                });
            }
        }

        let start = max_lag;
        let end = input.len() - max_lead;
        let valid_samples = end - start;

        let mut cols = vec![vec![Complex::new(0.0, 0.0); valid_samples]; terms.len()];

        for (j, &term) in terms.iter().enumerate() {
            for (row, slot) in cols[j].iter_mut().enumerate() {
                *slot = eval_gmp_basis_sample(input, start + row, term);
            }
        }

        let rhs: Vec<Complex<f64>> = (start..end)
            .map(|n| Complex::new(output[n].re.to_f64(), output[n].im.to_f64()))
            .collect();

        let coeffs_f64 = solve_complex_ls_qr(&cols, &rhs, cfg.ridge_lambda)?;
        let coeffs: Vec<Complex<F>> = coeffs_f64
            .iter()
            .map(|c| Complex::new(F::from_f64(c.re), F::from_f64(c.im)))
            .collect();

        let model = Self {
            terms,
            coeffs,
            max_lag,
            max_lead,
        };

        let mut pred = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        model.apply_into(input, &mut pred)?;
        let train_nmse_db = nmse_db(&pred[start..end], &output[start..end])?;

        Ok(GmpFitReport {
            model,
            train_nmse_db,
            valid_samples,
        })
    }

    /// Number of basis terms in this GMP model.
    #[must_use]
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }

    /// Borrow the GMP basis term descriptors.
    #[must_use]
    #[inline]
    pub fn terms(&self) -> &[GmpTerm] {
        &self.terms
    }

    /// Borrow the fitted complex coefficients matching [`Self::terms`].
    #[must_use]
    #[inline]
    pub fn coeffs(&self) -> &[Complex<F>] {
        &self.coeffs
    }

    /// Maximum past sample lag required before steady-state validity.
    #[must_use]
    #[inline]
    pub const fn max_lag(&self) -> usize {
        self.max_lag
    }

    /// Maximum future sample lead required for leading cross-terms (`0` when causal).
    #[must_use]
    #[inline]
    pub const fn max_lead(&self) -> usize {
        self.max_lead
    }

    /// Evaluate the GMP model on `input`, writing predictions into `output` with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `output.len() != input.len()`.
    pub fn apply_into(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), SpectralError> {
        if output.len() != input.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        for (n, out_slot) in output.iter_mut().enumerate() {
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;

            for (&term, &coeff) in self.terms.iter().zip(self.coeffs.iter()) {
                let phi = eval_gmp_basis_sample(input, n, term);
                let cr = coeff.re.to_f64();
                let ci = coeff.im.to_f64();

                acc_re += cr * phi.re - ci * phi.im;
                acc_im += cr * phi.im + ci * phi.re;
            }

            *out_slot = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
        }

        Ok(())
    }

    /// Evaluate the GMP model on `input`, allocating and returning the predicted waveform.
    #[must_use]
    pub fn apply(&self, input: &[Complex<F>]) -> Vec<Complex<F>> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        let _ = self.apply_into(input, &mut out);
        out
    }
}

/// Extract an Indirect Learning Architecture (`ILA`) Digital Pre-Distortion (`DPD`) [`GmpModel`]
/// from measured complex baseband PA input `pa_in` and PA output `pa_out`.
///
/// When `target_gain` is `None`, the linear complex gain $G = \langle y, x \rangle / \|x\|_2^2$
/// is estimated directly from the measured waveform pair. The post-distorter is then fitted from
/// `y[n] / G -> x[n]` and copied directly as the pre-distorter.
///
/// # Errors
///
/// Returns [`SpectralError::LengthMismatch`] if `pa_in.len() != pa_out.len()`, or
/// [`SpectralError::InvalidParameter`] if waveforms are empty, non-finite, zero-energy, or
/// `target_gain` is zero/non-finite.
pub fn extract_dpd_ila<F: Float>(
    pa_in: &[Complex<F>],
    pa_out: &[Complex<F>],
    cfg: &GmpConfig,
    target_gain: Option<Complex<F>>,
) -> Result<DpdReport<F>, SpectralError> {
    if pa_in.len() != pa_out.len() {
        return Err(SpectralError::LengthMismatch {
            expected: pa_in.len(),
            actual: pa_out.len(),
        });
    }

    if pa_in.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "extract_dpd_ila requires non-empty PA waveforms".into(),
        });
    }

    let gain = if let Some(g) = target_gain {
        let gr = g.re.to_f64();
        let gi = g.im.to_f64();

        if !gr.is_finite() || !gi.is_finite() || (gr * gr + gi * gi) <= 1e-30 {
            return Err(SpectralError::InvalidParameter {
                message: "target_gain must be finite and non-zero".into(),
            });
        }

        Complex::new(gr, gi)
    } else {
        let mut cross = Complex::new(0.0, 0.0);
        let mut power = 0.0_f64;

        for (&x, &y) in pa_in.iter().zip(pa_out.iter()) {
            let xc = Complex::new(x.re.to_f64(), x.im.to_f64());
            let yc = Complex::new(y.re.to_f64(), y.im.to_f64());

            if !xc.re.is_finite() || !xc.im.is_finite() || !yc.re.is_finite() || !yc.im.is_finite()
            {
                return Err(SpectralError::InvalidParameter {
                    message: "extract_dpd_ila waveforms must be finite".into(),
                });
            }

            cross += yc * xc.conj();
            power += xc.norm_sqr();
        }

        if power <= 1e-30 || cross.norm_sqr() <= 1e-30 {
            return Err(SpectralError::InvalidParameter {
                message: "extract_dpd_ila requires non-zero correlated PA waveforms".into(),
            });
        }

        Complex::new(cross.re / power, cross.im / power)
    };

    let gain_mag_sq = gain.norm_sqr();
    let inv_gain = Complex::new(gain.re / gain_mag_sq, -gain.im / gain_mag_sq);

    let normalized_out: Vec<Complex<F>> = pa_out
        .iter()
        .map(|&y| {
            let yc = Complex::new(y.re.to_f64(), y.im.to_f64());
            let z = yc * inv_gain;
            Complex::new(F::from_f64(z.re), F::from_f64(z.im))
        })
        .collect();

    let fit = GmpModel::fit(&normalized_out, pa_in, cfg)?;

    Ok(DpdReport {
        predistorter: fit.model,
        target_gain: Complex::new(F::from_f64(gain.re), F::from_f64(gain.im)),
        inverse_nmse_db: fit.train_nmse_db,
    })
}

// ============================================================================
// Truncated 1st + 3rd-Order Complex Baseband Volterra Series Model
// ============================================================================

/// Configuration for [`VolterraModel::fit`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolterraConfig {
    /// First-order linear memory length `M1 >= 1` (`x[n - l1]`, `l1 = 0..M1`).
    pub linear_memory: usize,

    /// Third-order baseband Volterra memory length `M3` (`x[n - l1] x[n - l2] conj(x[n - l3])`
    /// with `0 <= l1 <= l2 < M3`, `0 <= l3 < M3`; `0` disables 3rd-order terms).
    pub cubic_memory: usize,

    /// Tikhonov ridge regularization parameter `>= 0.0` (default `1e-12`).
    pub ridge_lambda: f64,
}

impl VolterraConfig {
    /// Construct a 1st + 3rd-order complex baseband Volterra configuration.
    #[must_use]
    pub const fn new(linear_memory: usize, cubic_memory: usize) -> Self {
        Self {
            linear_memory,
            cubic_memory,
            ridge_lambda: 1e-12,
        }
    }

    /// Override Tikhonov ridge regularization strength (`>= 0.0`).
    #[must_use]
    #[inline]
    pub const fn with_ridge_lambda(mut self, ridge_lambda: f64) -> Self {
        self.ridge_lambda = ridge_lambda;
        self
    }
}

/// Single complex baseband Volterra kernel term.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VolterraTerm {
    /// Linear memory tap `x[n - lag]`.
    Linear {
        /// Tap delay `lag >= 0`.
        lag: usize,
    },

    /// Symmetric 3rd-order baseband tap `x[n - l1] * x[n - l2] * conj(x[n - l3])` (`l1 <= l2`).
    Cubic {
        /// First non-conjugate delay `l1`.
        l1: usize,
        /// Second non-conjugate delay `l2 >= l1`.
        l2: usize,
        /// Conjugate delay `l3`.
        l3: usize,
    },
}

/// Fitted truncated 1st + 3rd-order complex baseband Volterra series model.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolterraModel<F: Float> {
    terms: Vec<VolterraTerm>,
    coeffs: Vec<Complex<F>>,
    max_lag: usize,
}

/// Fit diagnostics returned by [`VolterraModel::fit`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VolterraFitReport<F: Float> {
    /// Fitted Volterra behavioral model.
    pub model: VolterraModel<F>,

    /// Training Normalized Mean-Square Error in dB over valid interior samples.
    pub train_nmse_db: f64,

    /// Number of valid interior training samples used in regression.
    pub valid_samples: usize,
}

#[inline]
fn eval_volterra_term<F: Float>(
    input: &[Complex<F>],
    n: usize,
    term: VolterraTerm,
) -> Complex<f64> {
    match term {
        VolterraTerm::Linear { lag } => {
            if n < lag {
                Complex::new(0.0, 0.0)
            } else {
                let c = input[n - lag];
                Complex::new(c.re.to_f64(), c.im.to_f64())
            }
        }
        VolterraTerm::Cubic { l1, l2, l3 } => {
            if n < l1 || n < l2 || n < l3 {
                Complex::new(0.0, 0.0)
            } else {
                let c1 = input[n - l1];
                let c2 = input[n - l2];
                let c3 = input[n - l3];
                let x1 = Complex::new(c1.re.to_f64(), c1.im.to_f64());
                let x2 = Complex::new(c2.re.to_f64(), c2.im.to_f64());
                let x3 = Complex::new(c3.re.to_f64(), c3.im.to_f64());
                x1 * x2 * x3.conj()
            }
        }
    }
}

impl<F: Float> VolterraModel<F> {
    /// Fit a truncated 1st + 3rd-order baseband Volterra model mapping `input` to `output`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != output.len()`, or
    /// [`SpectralError::InvalidParameter`] if configuration is invalid or waveforms are non-finite
    /// or shorter than the configured memory depth.
    pub fn fit(
        input: &[Complex<F>],
        output: &[Complex<F>],
        cfg: &VolterraConfig,
    ) -> Result<VolterraFitReport<F>, SpectralError> {
        if input.len() != output.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        if cfg.linear_memory == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "Volterra linear_memory must be >= 1".into(),
            });
        }

        if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda < 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Volterra ridge_lambda must be finite and >= 0, got {}",
                    cfg.ridge_lambda
                ),
            });
        }

        let mut terms = Vec::new();

        for lag in 0..cfg.linear_memory {
            terms.push(VolterraTerm::Linear { lag });
        }

        for l1 in 0..cfg.cubic_memory {
            for l2 in l1..cfg.cubic_memory {
                for l3 in 0..cfg.cubic_memory {
                    terms.push(VolterraTerm::Cubic { l1, l2, l3 });
                }
            }
        }

        let max_lag = cfg
            .linear_memory
            .saturating_sub(1)
            .max(cfg.cubic_memory.saturating_sub(1));

        if input.len() <= max_lag {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "Volterra fit requires > {max_lag} samples, got {}",
                    input.len()
                ),
            });
        }

        for (&x, &y) in input.iter().zip(output.iter()) {
            if !x.re.to_f64().is_finite()
                || !x.im.to_f64().is_finite()
                || !y.re.to_f64().is_finite()
                || !y.im.to_f64().is_finite()
            {
                return Err(SpectralError::InvalidParameter {
                    message: "Volterra fit inputs must be finite".into(),
                });
            }
        }

        let start = max_lag;
        let valid_samples = input.len() - start;
        let mut cols = vec![vec![Complex::new(0.0, 0.0); valid_samples]; terms.len()];

        for (j, &term) in terms.iter().enumerate() {
            for (row, slot) in cols[j].iter_mut().enumerate() {
                *slot = eval_volterra_term(input, start + row, term);
            }
        }

        let rhs: Vec<Complex<f64>> = (start..input.len())
            .map(|n| Complex::new(output[n].re.to_f64(), output[n].im.to_f64()))
            .collect();

        let coeffs_f64 = solve_complex_ls_qr(&cols, &rhs, cfg.ridge_lambda)?;
        let coeffs: Vec<Complex<F>> = coeffs_f64
            .iter()
            .map(|c| Complex::new(F::from_f64(c.re), F::from_f64(c.im)))
            .collect();

        let model = Self {
            terms,
            coeffs,
            max_lag,
        };

        let mut pred = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        model.apply_into(input, &mut pred)?;
        let train_nmse_db = nmse_db(&pred[start..], &output[start..])?;

        Ok(VolterraFitReport {
            model,
            train_nmse_db,
            valid_samples,
        })
    }

    /// Number of Volterra kernel basis terms.
    #[must_use]
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.terms.len()
    }

    /// Borrow the Volterra kernel descriptors.
    #[must_use]
    #[inline]
    pub fn terms(&self) -> &[VolterraTerm] {
        &self.terms
    }

    /// Borrow the fitted complex kernel weights.
    #[must_use]
    #[inline]
    pub fn coeffs(&self) -> &[Complex<F>] {
        &self.coeffs
    }

    /// Maximum lag in samples.
    #[must_use]
    #[inline]
    pub const fn max_lag(&self) -> usize {
        self.max_lag
    }

    /// Evaluate the Volterra series into `output` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `output.len() != input.len()`.
    pub fn apply_into(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
    ) -> Result<(), SpectralError> {
        if output.len() != input.len() {
            return Err(SpectralError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }

        for (n, out_slot) in output.iter_mut().enumerate() {
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;

            for (&term, &coeff) in self.terms.iter().zip(self.coeffs.iter()) {
                let phi = eval_volterra_term(input, n, term);
                let cr = coeff.re.to_f64();
                let ci = coeff.im.to_f64();

                acc_re += cr * phi.re - ci * phi.im;
                acc_im += cr * phi.im + ci * phi.re;
            }

            *out_slot = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
        }

        Ok(())
    }

    /// Evaluate the Volterra series and return the predicted complex waveform.
    #[must_use]
    pub fn apply(&self, input: &[Complex<F>]) -> Vec<Complex<F>> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        let _ = self.apply_into(input, &mut out);
        out
    }
}
