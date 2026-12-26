//! Exact `$1 / f^\alpha$` colored flicker-noise filterbank synthesis (zero-allocation [`SosFilter`]
//! pole-zero cascades) and Verilog-A LRM 2.4 piecewise log-log `noise_table` minimum-phase
//! shaping filters (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Directly powers Spectre-class `.trannoise` transient flicker (`1/f`) and random-walk phase
//! (`1/f^2`) noise injection with `< 0.25 dB` PSD ripple across 6–10 frequency decades.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{PI, TAU};

use broomstick_core::{Elementary, Float};
use furrier_core::next_fast_len;

use crate::SpectralError;
use crate::cepstrum::minimum_phase_from_magnitude;
use crate::filter::{SosFilter, SosSection};
use crate::streaming::PartitionedConvolver;

/// Configuration for rational pole-zero `$1 / f^\alpha$` colored-noise filter synthesis.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ColoredNoiseOptions {
    /// Target PSD roll-off exponent `alpha` in `(0, 2]` (`S(f) ∝ 1 / f^alpha`).
    ///
    /// - `alpha = 1.0`: `1/f` pink / MOSFET flicker noise (`-10 dB/decade`).
    /// - `alpha = 2.0`: `1/f^2` Brownian / random-walk phase noise (`-20 dB/decade`).
    pub alpha: f64,

    /// Lower bound of the calibrated `$1 / f^\alpha$` band in Hz (`0 < f_min_hz < f_max_hz`).
    pub f_min_hz: f64,

    /// Upper bound of the calibrated `$1 / f^\alpha$` band in Hz (`f_max_hz < sample_rate_hz / 2`).
    pub f_max_hz: f64,

    /// Sampling frequency in Hz (`> 0`).
    pub sample_rate_hz: f64,

    /// Number of log-spaced pole-zero pairs per frequency decade (default `3`, giving `< 0.05 dB`
    /// theoretical ripple for `alpha = 1` across 6–10 decades).
    pub poles_per_decade: usize,

    /// Optional reference frequency in Hz where `|H(f_ref)|^2 == 1.0`.
    ///
    /// When `None`, defaults to the geometric center `sqrt(f_min_hz * f_max_hz)`.
    pub ref_freq_hz: Option<f64>,
}

impl ColoredNoiseOptions {
    /// Create a `$1 / f^\alpha$` colored-noise synthesis configuration covering
    /// `[f_min_hz, f_max_hz]` at `sample_rate_hz`.
    #[must_use]
    pub const fn new(alpha: f64, f_min_hz: f64, f_max_hz: f64, sample_rate_hz: f64) -> Self {
        Self {
            alpha,
            f_min_hz,
            f_max_hz,
            sample_rate_hz,
            poles_per_decade: 3,
            ref_freq_hz: None,
        }
    }

    /// Set the density of log-spaced pole-zero sections per frequency decade (`>= 1`, default `3`).
    #[must_use]
    #[inline]
    pub const fn with_poles_per_decade(mut self, poles_per_decade: usize) -> Self {
        self.poles_per_decade = poles_per_decade;
        self
    }

    /// Set the reference frequency in Hz where the filter power gain `|H(f_ref)|^2` is normalized
    /// to `1.0`.
    #[must_use]
    #[inline]
    pub const fn with_ref_freq_hz(mut self, ref_freq_hz: f64) -> Self {
        self.ref_freq_hz = Some(ref_freq_hz);
        self
    }
}

/// Synthesized rational `$1 / f^\alpha$` shaping filter with verified band diagnostics.
#[derive(Clone, Debug)]
pub struct ColoredNoiseFilter<F: Float> {
    filter: SosFilter<F>,
    alpha: f64,
    f_min_hz: f64,
    f_max_hz: f64,
    sample_rate_hz: f64,
    ref_freq_hz: f64,
    max_ripple_db: f64,
    actual_slope_db_per_decade: f64,
}

impl<F: Float> ColoredNoiseFilter<F> {
    /// Synthesize a deterministic, zero-allocation [`SosFilter`] cascade approximating
    /// `|H(f)|^2 ∝ 1 / f^alpha` across `[opts.f_min_hz, opts.f_max_hz]`.
    ///
    /// Places log-spaced real pole-zero pairs mapped via pre-warped bilinear transformation into
    /// first-order SOS stages (eliminating quadratic pole-pair coefficient cancellation even when
    /// `f_min_hz / sample_rate_hz <= 1e-9`).
    ///
    /// ```rust
    /// use furrier_spectral::{ColoredNoiseFilter, ColoredNoiseOptions};
    ///
    /// let opts = ColoredNoiseOptions::new(1.0, 10.0, 1.0e5, 1.0e6);
    /// let cnf = ColoredNoiseFilter::<f64>::new(&opts).unwrap();
    /// assert!(cnf.max_ripple_db() < 0.25);
    /// assert!((cnf.actual_slope_db_per_decade() + 10.0).abs() < 0.2);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `alpha` is outside `(0, 2]`,
    /// `sample_rate_hz <= 0`, `f_min_hz <= 0`, `f_min_hz >= f_max_hz`,
    /// `f_max_hz >= 0.49 * sample_rate_hz`, `poles_per_decade == 0`, or `ref_freq_hz` is outside
    /// `(0, sample_rate_hz / 2)`.
    pub fn new(opts: &ColoredNoiseOptions) -> Result<Self, SpectralError> {
        validate_colored_noise_options(opts)?;

        let fs = opts.sample_rate_hz;
        let alpha = opts.alpha;
        let ref_freq_hz = opts
            .ref_freq_hz
            .unwrap_or_else(|| Elementary::sqrt(opts.f_min_hz * opts.f_max_hz));

        let sections_f64 = synthesize_alpha_sos(
            alpha,
            opts.f_min_hz,
            opts.f_max_hz,
            fs,
            opts.poles_per_decade,
            ref_freq_hz,
        )?;

        let (max_ripple_db, actual_slope_db_per_decade) = evaluate_band_accuracy(
            &sections_f64,
            alpha,
            opts.f_min_hz,
            opts.f_max_hz,
            fs,
            ref_freq_hz,
        );

        let sections: Vec<SosSection<F>> = sections_f64
            .into_iter()
            .map(|s| SosSection {
                b0: F::from_f64(s.b0),
                b1: F::from_f64(s.b1),
                b2: F::from_f64(s.b2),
                a1: F::from_f64(s.a1),
                a2: F::from_f64(s.a2),
            })
            .collect();

        let filter = SosFilter::new(sections)?;

        Ok(Self {
            filter,
            alpha,
            f_min_hz: opts.f_min_hz,
            f_max_hz: opts.f_max_hz,
            sample_rate_hz: fs,
            ref_freq_hz,
            max_ripple_db,
            actual_slope_db_per_decade,
        })
    }

    /// Borrow the underlying zero-allocation [`SosFilter`].
    #[must_use]
    #[inline]
    pub fn sos_filter(&self) -> &SosFilter<F> {
        &self.filter
    }

    /// Mutably borrow the underlying [`SosFilter`].
    #[must_use]
    #[inline]
    pub fn sos_filter_mut(&mut self) -> &mut SosFilter<F> {
        &mut self.filter
    }

    /// Consume the wrapper and return the underlying [`SosFilter`].
    #[must_use]
    #[inline]
    pub fn into_sos_filter(self) -> SosFilter<F> {
        self.filter
    }

    /// Target exponent `alpha` (`S(f) ∝ 1 / f^alpha`).
    #[must_use]
    #[inline]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Calibrated lower corner frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn f_min_hz(&self) -> f64 {
        self.f_min_hz
    }

    /// Calibrated upper corner frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn f_max_hz(&self) -> f64 {
        self.f_max_hz
    }

    /// Sampling rate in Hz.
    #[must_use]
    #[inline]
    pub const fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }

    /// Normalization reference frequency in Hz where `|H(f_ref)|^2 == 1.0`.
    #[must_use]
    #[inline]
    pub const fn ref_freq_hz(&self) -> f64 {
        self.ref_freq_hz
    }

    /// Worst-case absolute PSD deviation from the ideal `1 / f^alpha` line across
    /// `[f_min_hz, f_max_hz]` in dB.
    #[must_use]
    #[inline]
    pub const fn max_ripple_db(&self) -> f64 {
        self.max_ripple_db
    }

    /// Least-squares log-log PSD slope of `|H(f)|^2` across `[f_min_hz, f_max_hz]` in dB/decade.
    #[must_use]
    #[inline]
    pub const fn actual_slope_db_per_decade(&self) -> f64 {
        self.actual_slope_db_per_decade
    }

    /// Filter a single white-noise sample in place with zero heap allocations.
    #[inline]
    pub fn process_sample(&mut self, x: F) -> F {
        self.filter.process_sample(x)
    }

    /// Filter a slice of white-noise samples in place with zero heap allocations.
    #[inline]
    pub fn process_in_place(&mut self, buf: &mut [F]) {
        self.filter.process_in_place(buf);
    }

    /// Reset all filter delay states to zero.
    #[inline]
    pub fn reset(&mut self) {
        self.filter.reset();
    }

    /// Evaluate the exact digital power response `|H(e^{j 2*pi*f/fs})|^2` at `freq_hz`.
    #[must_use]
    pub fn power_response_at(&self, freq_hz: f64) -> f64 {
        eval_sos_power_response_generic(self.filter.sections(), freq_hz, self.sample_rate_hz)
    }
}

/// Deterministic, zero-allocation `$1 / f^\alpha$` Gaussian colored-noise generator combining
/// a SplitMix64 Box–Muller white source with a [`ColoredNoiseFilter`] SOS cascade.
///
/// Calibrated so that with `psd_at_ref = 1.0`, the generated real time-series has one-sided
/// PSD `S(f) = psd_at_ref * (f_ref / f)^alpha` across `[f_min_hz, f_max_hz]`.
#[derive(Clone, Debug)]
pub struct ColoredNoiseGenerator<F: Float> {
    filter: ColoredNoiseFilter<F>,
    rng_state: u64,
    spare_normal: Option<f64>,
    white_sigma: f64,
}

impl<F: Float> ColoredNoiseGenerator<F> {
    /// Create a seeded `$1 / f^\alpha$` noise generator with target one-sided PSD `psd_at_ref`
    /// (`V^2/Hz`) at `opts.ref_freq_hz` (default `sqrt(f_min_hz * f_max_hz)`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `opts` is invalid or `psd_at_ref` is
    /// non-finite or `<= 0`.
    pub fn new(
        opts: &ColoredNoiseOptions,
        psd_at_ref: f64,
        seed: u64,
    ) -> Result<Self, SpectralError> {
        if !psd_at_ref.is_finite() || psd_at_ref <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "psd_at_ref must be finite and strictly positive".into(),
            });
        }

        let filter = ColoredNoiseFilter::new(opts)?;

        // Real white Gaussian noise with variance `sigma^2` has flat one-sided PSD
        // `S_w(f) = 2 * sigma^2 / fs` over `[0, fs / 2]`. Setting `sigma = sqrt(psd * fs / 2)`
        // yields `S_w(f) = psd_at_ref`, so output PSD is `psd_at_ref * |H(f)|^2`.
        let white_sigma = Elementary::sqrt(0.5 * psd_at_ref * opts.sample_rate_hz);

        Ok(Self {
            filter,
            rng_state: seed ^ 0xA076_1D64_78BD_642F,
            spare_normal: None,
            white_sigma,
        })
    }

    /// Borrow the underlying [`ColoredNoiseFilter`].
    #[must_use]
    #[inline]
    pub fn filter(&self) -> &ColoredNoiseFilter<F> {
        &self.filter
    }

    /// Advance the generator by `steps` warm-up samples to settle low-frequency SOS states before
    /// recording stationary noise.
    pub fn warm_up(&mut self, steps: usize) {
        for _ in 0..steps {
            let _ = self.next_sample();
        }
    }

    /// Generate the next `$1 / f^\alpha$` colored-noise sample with zero heap allocations.
    #[inline]
    pub fn next_sample(&mut self) -> F {
        let z = self.next_unit_normal();
        self.filter
            .process_sample(F::from_f64(z * self.white_sigma))
    }

    /// Fill `out` with consecutive `$1 / f^\alpha$` colored-noise samples with zero heap
    /// allocations.
    pub fn fill(&mut self, out: &mut [F]) {
        for slot in out.iter_mut() {
            *slot = self.next_sample();
        }
    }

    #[inline]
    fn next_unit_normal(&mut self) -> f64 {
        if let Some(cached) = self.spare_normal.take() {
            return cached;
        }

        let u1 = splitmix64_open_unit(&mut self.rng_state);
        let u2 = splitmix64_open_unit(&mut self.rng_state);
        let r = Elementary::sqrt(-2.0 * Elementary::ln(u1));
        let (s, c) = Elementary::sin_cos(TAU * u2);

        self.spare_normal = Some(r * s);
        r * c
    }
}

/// Synthesize a causal minimum-phase FIR shaping filter (`num_taps` coefficients) matching an
/// arbitrary Verilog-A LRM 2.4 piecewise log-log `noise_table` of `(freq_hz, psd)` points.
///
/// Between table entries `(f_i, S_i)` and `(f_{i+1}, S_{i+1})`, the target PSD is interpolated
/// linearly in `log(f)` vs. `log(S)` (`S(f) = S_i * (f / f_i)^beta`). Below the first frequency
/// entry and above the last entry, the boundary PSD values are held constant (exact Verilog-A
/// `noise_table_log` semantics).
///
/// The filter impulse response is normalized so that driving it with real white noise of variance
/// `sigma^2 = fs / 2` (unit one-sided PSD) produces one-sided PSD matching `table`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `table` has fewer than 2 points, frequencies
/// are not strictly increasing and finite (`>= 0`), any PSD value is non-finite or `<= 0`,
/// `sample_rate_hz <= 0`, or `num_taps < 8`.
pub fn synthesize_noise_table_fir(
    table: &[(f64, f64)],
    sample_rate_hz: f64,
    num_taps: usize,
) -> Result<Vec<f64>, SpectralError> {
    validate_noise_table(table, sample_rate_hz, num_taps)?;

    // Oversample the cepstral FFT grid by 4x to prevent circular quefrency aliasing.
    let n_fft = next_fast_len(num_taps.saturating_mul(4).max(256));
    let bins = n_fft / 2 + 1;
    let df = sample_rate_hz / (n_fft as f64);

    let mut target_mag = Vec::with_capacity(bins);
    for k in 0..bins {
        let f = (k as f64) * df;
        let psd = eval_log_log_table(table, f);
        target_mag.push(Elementary::sqrt(psd));
    }

    let full_min_phase = minimum_phase_from_magnitude(&target_mag, n_fft)?;
    let mut fir = full_min_phase[..num_taps].to_vec();

    // Apply a gentle half-cosine fade on the final 10% of taps to suppress truncation ripple.
    let fade_len = (num_taps / 10).max(2).min(num_taps);
    let fade_start = num_taps - fade_len;

    for i in 0..fade_len {
        let frac = (i as f64 + 0.5) / (fade_len as f64);
        let w = f64::midpoint(1.0, Elementary::cos(PI * frac));
        fir[fade_start + i] *= w;
    }

    Ok(fir)
}

/// Streaming Verilog-A `noise_table` colored-noise shaper backed by a causal minimum-phase FIR
/// filter and uniform-partitioned overlap-save ([`PartitionedConvolver`]) block processing.
#[derive(Clone, Debug)]
pub struct NoiseTableShaper {
    fir: Vec<f64>,
    convolver: PartitionedConvolver<f64>,
    sample_rate_hz: f64,
    rng_state: u64,
    spare_normal: Option<f64>,
    white_sigma: f64,
}

impl NoiseTableShaper {
    /// Synthesize a causal minimum-phase `noise_table` shaper with `num_taps` FIR taps and
    /// partitioned block size `block_size`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if the noise table, `sample_rate_hz`,
    /// `num_taps`, or `block_size` is invalid.
    pub fn new(
        table: &[(f64, f64)],
        sample_rate_hz: f64,
        num_taps: usize,
        block_size: usize,
        seed: u64,
    ) -> Result<Self, SpectralError> {
        let fir = synthesize_noise_table_fir(table, sample_rate_hz, num_taps)?;
        let convolver = PartitionedConvolver::new(&fir, block_size)?;
        let white_sigma = Elementary::sqrt(0.5 * sample_rate_hz);

        Ok(Self {
            fir,
            convolver,
            sample_rate_hz,
            rng_state: seed ^ 0xE703_7ED1_A0B4_28DB,
            spare_normal: None,
            white_sigma,
        })
    }

    /// Borrow the synthesized minimum-phase FIR impulse response.
    #[must_use]
    #[inline]
    pub fn fir_taps(&self) -> &[f64] {
        &self.fir
    }

    /// Block size of the underlying [`PartitionedConvolver`].
    #[must_use]
    #[inline]
    pub fn block_size(&self) -> usize {
        self.convolver.block_size()
    }

    /// Sampling frequency in Hz.
    #[must_use]
    #[inline]
    pub const fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz
    }

    /// Shape an externally provided white-noise block of length `self.block_size()` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `white_block.len()` or `output.len()` differs
    /// from `self.block_size()`.
    pub fn shape_block(
        &mut self,
        white_block: &[f64],
        output: &mut [f64],
    ) -> Result<(), SpectralError> {
        self.convolver.process_block(white_block, output)
    }

    /// Generate `num_samples` stationary shaped-noise samples matching the configured `noise_table`.
    ///
    /// Automatically warms up the convolver for `fir_taps().len()` samples on the first call if
    /// desired via [`Self::warm_up`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an internal block FFT fails.
    pub fn generate(&mut self, num_samples: usize) -> Result<Vec<f64>, SpectralError> {
        let bs = self.convolver.block_size();
        let mut white = vec![0.0_f64; bs];
        let mut shaped = vec![0.0_f64; bs];
        let mut out = Vec::with_capacity(num_samples);

        while out.len() < num_samples {
            for w in &mut white {
                *w = self.next_unit_normal() * self.white_sigma;
            }
            self.convolver.process_block(&white, &mut shaped)?;

            let take = (num_samples - out.len()).min(bs);
            out.extend_from_slice(&shaped[..take]);
        }

        Ok(out)
    }

    /// Run `blocks` warm-up blocks through the convolver to flush initial zero-state transients.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an internal block FFT fails.
    pub fn warm_up(&mut self, blocks: usize) -> Result<(), SpectralError> {
        let bs = self.convolver.block_size();
        let mut white = vec![0.0_f64; bs];
        let mut shaped = vec![0.0_f64; bs];

        for _ in 0..blocks {
            for w in &mut white {
                *w = self.next_unit_normal() * self.white_sigma;
            }
            self.convolver.process_block(&white, &mut shaped)?;
        }

        Ok(())
    }

    #[inline]
    fn next_unit_normal(&mut self) -> f64 {
        if let Some(cached) = self.spare_normal.take() {
            return cached;
        }

        let u1 = splitmix64_open_unit(&mut self.rng_state);
        let u2 = splitmix64_open_unit(&mut self.rng_state);
        let r = Elementary::sqrt(-2.0 * Elementary::ln(u1));
        let (s, c) = Elementary::sin_cos(TAU * u2);

        self.spare_normal = Some(r * s);
        r * c
    }
}

/// Evaluate a Verilog-A LRM 2.4 piecewise log-log `noise_table` at frequency `freq_hz`.
///
/// Holds boundary values constant outside `[table[0].0, table[last].0]`.
#[must_use]
pub fn eval_log_log_table(table: &[(f64, f64)], freq_hz: f64) -> f64 {
    debug_assert!(!table.is_empty());

    if table.len() == 1 || freq_hz <= table[0].0 {
        return table[0].1;
    }

    let last = table.len() - 1;
    if freq_hz >= table[last].0 {
        return table[last].1;
    }

    // Binary search for enclosing segment `[table[lo], table[lo + 1]]`.
    let mut lo = 0usize;
    let mut hi = last;

    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if table[mid].0 <= freq_hz {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    let (f0, s0) = table[lo];
    let (f1, s1) = table[lo + 1];

    if f0 <= 0.0 {
        // Linear interpolation if the table starts at exact DC (f0 == 0).
        let t = ((freq_hz - f0) / (f1 - f0)).clamp(0.0, 1.0);
        return Elementary::exp(Elementary::ln(s0) * (1.0 - t) + Elementary::ln(s1) * t);
    }

    let log_t =
        (Elementary::ln(freq_hz) - Elementary::ln(f0)) / (Elementary::ln(f1) - Elementary::ln(f0));
    let log_s = Elementary::ln(s0) + log_t * (Elementary::ln(s1) - Elementary::ln(s0));

    Elementary::exp(log_s)
}

fn validate_colored_noise_options(opts: &ColoredNoiseOptions) -> Result<(), SpectralError> {
    if !opts.alpha.is_finite() || opts.alpha <= 0.0 || opts.alpha > 2.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!("alpha must be finite and in (0, 2], got {}", opts.alpha),
        });
    }

    if !opts.sample_rate_hz.is_finite() || opts.sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and strictly positive".into(),
        });
    }

    let nyq = 0.5 * opts.sample_rate_hz;
    if !opts.f_min_hz.is_finite()
        || !opts.f_max_hz.is_finite()
        || opts.f_min_hz <= 0.0
        || opts.f_min_hz >= opts.f_max_hz
        || opts.f_max_hz >= 0.49 * opts.sample_rate_hz
    {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "require 0 < f_min_hz < f_max_hz < 0.49 * fs (got [{}, {}] for fs={})",
                opts.f_min_hz, opts.f_max_hz, opts.sample_rate_hz
            ),
        });
    }

    if opts.poles_per_decade == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "poles_per_decade must be at least 1".into(),
        });
    }

    if let Some(f_ref) = opts.ref_freq_hz
        && (!f_ref.is_finite() || f_ref <= 0.0 || f_ref >= nyq)
    {
        return Err(SpectralError::InvalidParameter {
            message: format!("ref_freq_hz must lie strictly inside (0, {nyq}), got {f_ref}"),
        });
    }

    Ok(())
}

fn validate_noise_table(
    table: &[(f64, f64)],
    sample_rate_hz: f64,
    num_taps: usize,
) -> Result<(), SpectralError> {
    if table.len() < 2 {
        return Err(SpectralError::InvalidParameter {
            message: "noise_table requires at least 2 (freq_hz, psd) points".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be finite and strictly positive".into(),
        });
    }

    if num_taps < 8 {
        return Err(SpectralError::InvalidParameter {
            message: "num_taps must be at least 8".into(),
        });
    }

    let mut prev_f = -1.0_f64;
    for &(f, s) in table {
        if !f.is_finite() || f < 0.0 || f <= prev_f {
            return Err(SpectralError::InvalidParameter {
                message:
                    "noise_table frequencies must be finite, non-negative, and strictly increasing"
                        .into(),
            });
        }
        if !s.is_finite() || s <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "noise_table PSD values must be finite and strictly positive".into(),
            });
        }
        prev_f = f;
    }

    Ok(())
}

/// Construct a pre-warped bilinear cascade of first-order real pole-zero sections (`b2 = a2 = 0`)
/// approximating `|H(f)|^2 = (f_ref / f)^alpha` across `[f_min_hz, f_max_hz]`.
fn synthesize_alpha_sos(
    alpha: f64,
    f_min_hz: f64,
    f_max_hz: f64,
    fs: f64,
    poles_per_decade: usize,
    ref_freq_hz: f64,
) -> Result<Vec<SosSection<f64>>, SpectralError> {
    // Work in the bilinear-prewarped analog frequency coordinate `c = tan(pi * f / fs)` so
    // frequency warping near Nyquist is compensated analytically!
    let c_min_band = Elementary::tan(PI * f_min_hz / fs);
    let c_max_band = Elementary::tan(PI * f_max_hz / fs);

    // Extend the cascade 0.65 decade below `f_min` and 0.65 decade above `f_max` in warped
    // frequency `c` so band-edge roll-off stays well outside `[f_min, f_max]`.
    let pad_factor = Elementary::powf(10.0, 0.65);
    let c_lo = (c_min_band / pad_factor).max(1e-13);
    let c_hi = c_max_band * pad_factor;

    let mut sections = Vec::new();

    if (2.0 - alpha).abs() < 1e-9 {
        // Exact limit `alpha -> 2`: telescoping zeros cancel poles, collapsing to a single
        // leaky integrator `(s + z_c) / (s + p_c)`. Choosing `z_c` to match the exact bilinear
        // warp excess `W(f_max)^2 - 1` cancels `tan(pi f / fs)` high-frequency bending analytically!
        let wide_pad = Elementary::powf(10.0, 1.5);
        let p_c = (c_min_band / wide_pad).max(1e-13);

        let x_max = PI * f_max_hz / fs;
        let warp = c_max_band / x_max;
        let warp_excess = (warp * warp - 1.0).max(0.0);
        let z_c = if warp_excess > 1e-6 {
            c_max_band / Elementary::sqrt(warp_excess)
        } else {
            c_max_band * wide_pad
        };
        sections.push(bilinear_first_order_section(p_c, z_c));
    } else {
        let decades = Elementary::log10(c_hi / c_lo).max(0.25);
        let n_sections = (Float::ceil(decades * (poles_per_decade as f64)) as usize).max(2);
        let r = Elementary::powf(c_hi / c_lo, 1.0 / (n_sections as f64));
        let pz_ratio = Elementary::powf(r, 0.5 * alpha);

        // Center each pole-zero pair symmetrically around its geometric slot center.
        let shift = Elementary::powf(r, 0.5 * (1.0 - 0.5 * alpha));

        for k in 0..n_sections {
            let p_c = c_lo * Elementary::powf(r, k as f64) * shift;
            let z_c = p_c * pz_ratio;
            sections.push(bilinear_first_order_section(p_c, z_c));
        }

        // Compensate bilinear `tan(pi f / fs)` compression near `f_max` when `f_max / fs` is large.
        let x_max = PI * f_max_hz / fs;
        let warp = c_max_band / x_max;
        let warp_pow = Elementary::powf(warp, alpha);
        if warp_pow > 1.005 {
            let z_comp = c_max_band / Elementary::sqrt(warp_pow - 1.0);
            let p_comp = z_comp * 100.0;
            sections.push(bilinear_first_order_section(p_comp, z_comp));
        }
    }

    if sections.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "failed to synthesize colored-noise pole-zero sections".into(),
        });
    }

    // Normalize overall gain so `|H(ref_freq_hz)|^2 == 1.0` (absorbing scale into the first stage).
    let power_ref = eval_sos_power_response_f64(&sections, ref_freq_hz, fs);
    if !power_ref.is_finite() || power_ref <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "colored-noise filter produced non-positive gain at ref_freq_hz".into(),
        });
    }

    let gain = 1.0 / Elementary::sqrt(power_ref);
    sections[0].b0 *= gain;
    sections[0].b1 *= gain;

    Ok(sections)
}

/// Bilinear mapping of normalized analog first-order section `(s + c_z) / (s + c_p)`
/// (where `s` is normalized by `2 * fs`, so `s = (1 - z^-1) / (1 + z^-1)`):
///
/// `H(z) = ((1 + c_z) + (c_z - 1) z^-1) / ((1 + c_p) + (c_p - 1) z^-1)`.
#[inline]
fn bilinear_first_order_section(c_p: f64, c_z: f64) -> SosSection<f64> {
    let inv_a0 = 1.0 / (1.0 + c_p);
    let b0 = (1.0 + c_z) * inv_a0;
    let b1 = (c_z - 1.0) * inv_a0;
    let a1 = (c_p - 1.0) * inv_a0;

    SosSection {
        b0,
        b1,
        b2: 0.0,
        a1,
        a2: 0.0,
    }
}

fn eval_sos_power_response_f64(sections: &[SosSection<f64>], freq_hz: f64, fs: f64) -> f64 {
    let omega = TAU * freq_hz / fs;
    let (s1, c1) = Elementary::sin_cos(omega);
    let (s2, c2) = Elementary::sin_cos(2.0 * omega);

    let mut mag2 = 1.0_f64;

    for sec in sections {
        let num_re = sec.b0 + sec.b1 * c1 + sec.b2 * c2;
        let num_im = -sec.b1 * s1 - sec.b2 * s2;
        let den_re = 1.0 + sec.a1 * c1 + sec.a2 * c2;
        let den_im = -sec.a1 * s1 - sec.a2 * s2;

        let num2 = num_re * num_re + num_im * num_im;
        let den2 = den_re * den_re + den_im * den_im;
        mag2 *= num2 / den2.max(1e-300);
    }

    mag2
}

fn eval_sos_power_response_generic<F: Float>(
    sections: &[SosSection<F>],
    freq_hz: f64,
    fs: f64,
) -> f64 {
    let omega = TAU * freq_hz / fs;
    let (s1, c1) = Elementary::sin_cos(omega);
    let (s2, c2) = Elementary::sin_cos(2.0 * omega);

    let mut mag2 = 1.0_f64;

    for sec in sections {
        let b0 = sec.b0.to_f64();
        let b1 = sec.b1.to_f64();
        let b2 = sec.b2.to_f64();
        let a1 = sec.a1.to_f64();
        let a2 = sec.a2.to_f64();

        let num_re = b0 + b1 * c1 + b2 * c2;
        let num_im = -b1 * s1 - b2 * s2;
        let den_re = 1.0 + a1 * c1 + a2 * c2;
        let den_im = -a1 * s1 - a2 * s2;

        let num2 = num_re * num_re + num_im * num_im;
        let den2 = den_re * den_re + den_im * den_im;
        mag2 *= num2 / den2.max(1e-300);
    }

    mag2
}

/// Measure worst-case PSD ripple (dB) and fitted log-log slope (dB/decade) across `[f_min, f_max]`.
fn evaluate_band_accuracy(
    sections: &[SosSection<f64>],
    alpha: f64,
    f_min_hz: f64,
    f_max_hz: f64,
    fs: f64,
    ref_freq_hz: f64,
) -> (f64, f64) {
    let n_pts = 128usize;
    let log_min = Elementary::log10(f_min_hz);
    let log_max = Elementary::log10(f_max_hz);
    let log_ref = Elementary::log10(ref_freq_hz);

    let mut xs = Vec::with_capacity(n_pts);
    let mut ys = Vec::with_capacity(n_pts);
    let mut max_err_db = 0.0_f64;

    for i in 0..n_pts {
        let frac = (i as f64) / ((n_pts - 1) as f64);
        let log_f = log_min + frac * (log_max - log_min);
        let f = Elementary::powf(10.0, log_f);

        let actual_db =
            10.0 * Elementary::log10(eval_sos_power_response_f64(sections, f, fs).max(1e-300));
        let target_db = -10.0 * alpha * (log_f - log_ref);

        max_err_db = max_err_db.max((actual_db - target_db).abs());
        xs.push(log_f);
        ys.push(actual_db);
    }

    let n = n_pts as f64;
    let mean_x: f64 = xs.iter().sum::<f64>() / n;
    let mean_y: f64 = ys.iter().sum::<f64>() / n;

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }

    let slope = if den > 0.0 { num / den } else { -10.0 * alpha };

    (max_err_db, slope)
}

/// SplitMix64 uniform double in `(0, 1)` safe for `ln(u)`.
#[inline]
fn splitmix64_open_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;

    (((z >> 11) as f64) + 0.5) / ((1u64 << 53) as f64)
}
