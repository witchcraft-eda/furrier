//! Higher-order spectra: bispectrum, bicoherence, trispectrum, and tricoherence estimators.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::{FftWorkspace, RfftPlan};

use crate::SpectralError;
use crate::psd::Detrend;
use crate::window::{Window, WindowCoefficients, WindowSymmetry};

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
