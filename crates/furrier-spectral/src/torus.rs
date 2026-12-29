//! Real quasi-periodic multi-tone torus FFT plans for Harmonic Balance (`HB`) and
//! multi-rate nonlinear RF simulation.
//!
//! Uses real-to-complex FFTs (`RfftPlan` in 1-tone mode, `RfftPlan2D` in 2-tone mode)
//! to pack/unpack Hermitian conjugate-symmetric spectra in half the memory and roughly
//! twice the throughput of a full complex torus transform.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan, RfftPlan2D, RfftPlanNd, next_fast_len};

use crate::{SpectralError, check_stack};

/// Multi-tone harmonic index truncation rule for 2-tone quasi-periodic grids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TorusTruncation {
    /// Box (rectangular) truncation: `|k1| <= h1` and `|k2| <= h2`.
    #[default]
    Box,
    /// Diamond (total-order) truncation: `|k1| * h2 + |k2| * h1 <= h1 * h2`.
    Diamond,
}

/// Configuration for [`RealTorusPlan`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TorusConfig {
    /// Primary fundamental frequency in Hz (`> 0`).
    pub f1_hz: f64,
    /// Maximum harmonic order along tone 1 (`>= 1`).
    pub h1: usize,
    /// Optional second fundamental frequency in Hz (`> 0`) for 2-tone intermodulation grids.
    pub f2_hz: Option<f64>,
    /// Maximum harmonic order along tone 2 (required `>= 1` when `f2_hz` is `Some`).
    pub h2: usize,
    /// Multi-tone truncation rule (applies when `f2_hz` is `Some`).
    pub truncation: TorusTruncation,
    /// Anti-aliasing oversampling factor (`>= 1`, typically `2` or `4`).
    pub oversample: usize,
}

impl TorusConfig {
    /// Construct a 1-tone harmonic torus configuration with oversampling factor `2`.
    #[must_use]
    pub fn one_tone(f1_hz: f64, h1: usize) -> Self {
        Self {
            f1_hz,
            h1,
            f2_hz: None,
            h2: 0,
            truncation: TorusTruncation::Box,
            oversample: 2,
        }
    }

    /// Construct a 2-tone quasi-periodic torus configuration with oversampling factor `2`.
    #[must_use]
    pub fn two_tone(
        f1_hz: f64,
        h1: usize,
        f2_hz: f64,
        h2: usize,
        truncation: TorusTruncation,
    ) -> Self {
        Self {
            f1_hz,
            h1,
            f2_hz: Some(f2_hz),
            h2,
            truncation,
            oversample: 2,
        }
    }

    /// Set the anti-aliasing oversampling factor (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_oversample(mut self, oversample: usize) -> Self {
        self.oversample = oversample;
        self
    }

    /// Set the multi-tone harmonic truncation rule.
    #[must_use]
    #[inline]
    pub const fn with_truncation(mut self, truncation: TorusTruncation) -> Self {
        self.truncation = truncation;
        self
    }
}

#[derive(Clone, Copy, Debug)]
enum ToneMapping {
    /// Tone lives in column 0 (`k2 == 0`), where both `pos_idx` and `conj_idx` lie inside
    /// the real half-spectrum.
    DcCol { pos_idx: usize, conj_idx: usize },
    /// Tone bin `(m1, m2)` has `0 < m2 < s2 / 2` (or 1D `0 < k1 < s1 / 2`) so its conjugate
    /// lies outside the half-spectrum and is reconstructed automatically by `RfftPlan` / `RfftPlan2D`.
    Direct(usize),
    /// Tone bin has `m2 > s2 / 2`, so its conjugate partner `(c1, s2 - m2)` sits strictly
    /// inside the half-spectrum at `conj_idx`.
    Conjugated(usize),
}

#[derive(Clone, Debug)]
enum TorusBackend<F: Float> {
    OneTone(RfftPlan<F>),
    TwoTone(RfftPlan2D<F>),
}

/// Real quasi-periodic multi-tone Fourier transform plan (`spec[0..K] <-> samples[0..S1*S2]`).
///
/// Represents real-valued multi-tone waveforms by their nonnegative canonical Fourier series
/// coefficients `spec[0..num_tones]`, where `tones[0] = (0, 0)` is real DC (`spec[0].im == 0`)
/// and each tone `t >= 1` represents the conjugate pair `spec[t] * exp(+i*w_t*t) + conj(spec[t]) * exp(-i*w_t*t)`.
#[derive(Clone, Debug)]
pub struct RealTorusPlan<F: Float> {
    tones: Vec<(i32, i32)>,
    f2_hz: Option<f64>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    mappings: Vec<ToneMapping>,
    s1: usize,
    s2: usize,
    s_total: usize,
    inv_s_total: F,
    spec_buf_len: usize,
    backend: TorusBackend<F>,
}

impl<F: Float> RealTorusPlan<F> {
    /// Build a real-FFT-backed quasi-periodic torus plan from `config`.
    ///
    /// # Errors
    ///
    /// Rejects non-positive/non-finite frequencies, zero harmonic order, or zero oversampling.
    pub fn new(config: TorusConfig) -> Result<Self, SpectralError> {
        if !config.f1_hz.is_finite() || config.f1_hz <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            });
        }

        if config.h1 == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "h1 must be at least 1".into(),
            });
        }

        if config.oversample == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            });
        }

        if let Some(f2) = config.f2_hz {
            if !f2.is_finite() || f2 <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "f2_hz must be positive and finite".into(),
                });
            }

            if config.h2 == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: "h2 must be at least 1 when f2_hz is set".into(),
                });
            }
        }

        let mut raw_tones: Vec<(f64, i32, i32)> = Vec::new();

        if let Some(f2) = config.f2_hz {
            let h1 = i32::try_from(config.h1).map_err(|_| SpectralError::InvalidParameter {
                message: "h1 exceeds i32 range".into(),
            })?;
            let h2 = i32::try_from(config.h2).map_err(|_| SpectralError::InvalidParameter {
                message: "h2 exceeds i32 range".into(),
            })?;
            let f_scale = config.f1_hz.max(f2);
            let eps = 1e-12 * f_scale;

            for k1 in -h1..=h1 {
                for k2 in -h2..=h2 {
                    if k1 == 0 && k2 == 0 {
                        continue;
                    }
                    if config.truncation == TorusTruncation::Diamond
                        && (k1.abs() * h2 + k2.abs() * h1) > (h1 * h2)
                    {
                        continue;
                    }

                    let f = (k1 as f64) * config.f1_hz + (k2 as f64) * f2;
                    let keep = if f > eps {
                        true
                    } else if f < -eps {
                        false
                    } else {
                        k1 > 0 || (k1 == 0 && k2 > 0)
                    };

                    if keep {
                        raw_tones.push((f.max(0.0), k1, k2));
                    }
                }
            }

            raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        } else {
            let h1 = i32::try_from(config.h1).map_err(|_| SpectralError::InvalidParameter {
                message: "h1 exceeds i32 range".into(),
            })?;

            for k1 in 1..=h1 {
                raw_tones.push(((k1 as f64) * config.f1_hz, k1, 0));
            }
        }

        let mut tones = Vec::with_capacity(1 + raw_tones.len());
        let mut freqs_hz = Vec::with_capacity(1 + raw_tones.len());
        let mut omegas = Vec::with_capacity(1 + raw_tones.len());
        tones.push((0, 0));
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, k1, k2) in raw_tones {
            tones.push((k1, k2));
            freqs_hz.push(f);
            omegas.push(core::f64::consts::TAU * f);
        }

        let min_s1 = config
            .oversample
            .checked_mul(2 * config.h1 + 1)
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "torus s1 grid size overflow".into(),
            })?
            .max(4);
        let s1 = next_fast_len(min_s1);

        if config.f2_hz.is_some() {
            let min_s2 = config
                .oversample
                .checked_mul(2 * config.h2 + 1)
                .ok_or_else(|| SpectralError::InvalidParameter {
                    message: "torus s2 grid size overflow".into(),
                })?
                .max(4);
            let s2 = next_fast_len(min_s2);
            let s_total = s1
                .checked_mul(s2)
                .ok_or_else(|| SpectralError::InvalidParameter {
                    message: "torus grid s1 * s2 overflow".into(),
                })?;

            let rfft2d = RfftPlan2D::<F>::new(s1, s2)?;
            let (sr, sc) = rfft2d.spectrum_shape();
            let mut mappings = Vec::with_capacity(tones.len());
            mappings.push(ToneMapping::Direct(0));

            for &(k1, k2) in &tones[1..] {
                let m1 = k1.rem_euclid(s1 as i32) as usize;
                let c1 = (-k1).rem_euclid(s1 as i32) as usize;

                if k2 == 0 {
                    mappings.push(ToneMapping::DcCol {
                        pos_idx: m1 * sc,
                        conj_idx: c1 * sc,
                    });
                } else if k2 > 0 {
                    mappings.push(ToneMapping::Direct(m1 * sc + (k2 as usize)));
                } else {
                    mappings.push(ToneMapping::Conjugated(c1 * sc + ((-k2) as usize)));
                }
            }

            let spec_buf_len = sr * sc;

            Ok(Self {
                tones,
                f2_hz: config.f2_hz,
                freqs_hz,
                omegas,
                mappings,
                s1,
                s2,
                s_total,
                inv_s_total: F::from_f64(1.0 / (s_total as f64)),
                spec_buf_len,
                backend: TorusBackend::TwoTone(rfft2d),
            })
        } else {
            let rfft1d = RfftPlan::<F>::new(s1)?;
            let mut mappings = Vec::with_capacity(tones.len());
            mappings.push(ToneMapping::Direct(0));

            for &(k1, _) in &tones[1..] {
                mappings.push(ToneMapping::Direct(k1 as usize));
            }

            let spec_buf_len = rfft1d.spectrum_len();

            Ok(Self {
                tones,
                f2_hz: None,
                freqs_hz,
                omegas,
                mappings,
                s1,
                s2: 1,
                s_total: s1,
                inv_s_total: F::from_f64(1.0 / (s1 as f64)),
                spec_buf_len,
                backend: TorusBackend::OneTone(rfft1d),
            })
        }
    }

    /// Canonical nonnegative tone index pairs `(k1, k2)`, with `tones()[0] == (0, 0)`.
    #[must_use]
    #[inline]
    pub fn tones(&self) -> &[(i32, i32)] {
        &self.tones
    }

    /// Physical frequencies `k1*f1 + k2*f2 >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2*pi*(k1*f1 + k2*f2)` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Update the primary fundamental frequency `f1_hz` in place, rescaling `freqs_hz` and
    /// `omegas` without reallocating FFT plans (ideal for autonomous oscillator Harmonic Balance).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `f1_hz` is not positive and finite.
    pub fn update_f1(&mut self, f1_hz: f64) -> Result<(), SpectralError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            });
        }

        let f2 = self.f2_hz.unwrap_or(0.0);
        for (i, &(k1, k2)) in self.tones.iter().enumerate() {
            let f = ((k1 as f64) * f1_hz + (k2 as f64) * f2).max(0.0);
            self.freqs_hz[i] = f;
            self.omegas[i] = core::f64::consts::TAU * f;
        }

        Ok(())
    }

    /// Number of canonical tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.tones.len()
    }

    /// Time/torus grid dimensions `(s1, s2)` (`s2 == 1` for 1-tone plans).
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> (usize, usize) {
        (self.s1, self.s2)
    }

    /// Total time/torus sample count `s1 * s2`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.s_total
    }

    /// Scratch requirement for [`Self::ifft_real_with_stack`] and [`Self::fft_real_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let fft_req = match &self.backend {
            TorusBackend::OneTone(p) => p.forward_scratch_req().or(p.inverse_scratch_req()),
            TorusBackend::TwoTone(p) => p.forward_scratch_req().or(p.inverse_scratch_req()),
        };

        StackReq::new::<Complex<F>>(self.spec_buf_len).and(fft_req)
    }

    /// Synthesize real torus samples `out_samples[0..num_samples]` from canonical Fourier
    /// series coefficients `spec[0..num_tones]` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()` or
    /// `out_samples.len() != self.num_samples()`, or [`SpectralError::Fft`] if `stack` is smaller
    /// than [`Self::scratch_req`] (`FftError::ScratchTooSmall`) or the underlying inverse FFT
    /// fails.
    pub fn ifft_real_with_stack(
        &self,
        spec: &[Complex<F>],
        out_samples: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if spec.len() != self.tones.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.tones.len(),
                actual: spec.len(),
            });
        }

        if out_samples.len() != self.s_total {
            return Err(SpectralError::LengthMismatch {
                expected: self.s_total,
                actual: out_samples.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (mut half, rest) =
            stack.make_with(self.spec_buf_len, |_| Complex::new(F::ZERO, F::ZERO));
        half[0] = Complex::new(spec[0].re, F::ZERO);

        for (&v, &map) in spec[1..].iter().zip(self.mappings[1..].iter()) {
            match map {
                ToneMapping::Direct(idx) => {
                    half[idx] = v;
                }
                ToneMapping::Conjugated(conj_idx) => {
                    half[conj_idx] = Complex::new(v.re, -v.im);
                }
                ToneMapping::DcCol { pos_idx, conj_idx } => {
                    half[pos_idx] = v;
                    half[conj_idx] = Complex::new(v.re, -v.im);
                }
            }
        }

        match &self.backend {
            TorusBackend::OneTone(p) => {
                p.inverse_with_stack(&half, out_samples, rest)?;
            }
            TorusBackend::TwoTone(p) => {
                p.inverse_with_stack(&half, out_samples, rest)?;
            }
        }

        Ok(())
    }

    /// Analyze real torus samples `samples[0..num_samples]` into canonical Fourier series
    /// coefficients `spec_out[0..num_tones]` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()` or
    /// `spec_out.len() != self.num_tones()`, or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::scratch_req`] (`FftError::ScratchTooSmall`) or the underlying forward FFT fails.
    pub fn fft_real_with_stack(
        &self,
        samples: &[F],
        spec_out: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if samples.len() != self.s_total {
            return Err(SpectralError::LengthMismatch {
                expected: self.s_total,
                actual: samples.len(),
            });
        }

        if spec_out.len() != self.tones.len() {
            return Err(SpectralError::LengthMismatch {
                expected: self.tones.len(),
                actual: spec_out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (mut half, rest) =
            stack.make_with(self.spec_buf_len, |_| Complex::new(F::ZERO, F::ZERO));

        match &self.backend {
            TorusBackend::OneTone(p) => {
                p.forward_with_stack(samples, &mut half, rest)?;
            }
            TorusBackend::TwoTone(p) => {
                p.forward_with_stack(samples, &mut half, rest)?;
            }
        }

        let scale = self.inv_s_total;
        spec_out[0] = Complex::new(half[0].re * scale, F::ZERO);

        for (dst, &map) in spec_out[1..].iter_mut().zip(self.mappings[1..].iter()) {
            match map {
                ToneMapping::Direct(idx) | ToneMapping::DcCol { pos_idx: idx, .. } => {
                    let z = half[idx];
                    *dst = Complex::new(z.re * scale, z.im * scale);
                }
                ToneMapping::Conjugated(conj_idx) => {
                    let z = half[conj_idx];
                    *dst = Complex::new(z.re * scale, -(z.im * scale));
                }
            }
        }

        Ok(())
    }

    /// Synthesize real torus samples into `out_samples` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()` or
    /// `out_samples.len() != self.num_samples()`, or [`SpectralError::Fft`] if the underlying
    /// inverse FFT fails.
    #[inline]
    pub fn ifft_real_with(
        &self,
        spec: &[Complex<F>],
        out_samples: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.ifft_real_with_stack(spec, out_samples, stack)
    }

    /// Analyze real torus samples into `spec_out` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()` or
    /// `spec_out.len() != self.num_tones()`, or [`SpectralError::Fft`] if the underlying forward
    /// FFT fails.
    #[inline]
    pub fn fft_real_with(
        &self,
        samples: &[F],
        spec_out: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.fft_real_with_stack(samples, spec_out, stack)
    }

    /// Convenience allocating inverse torus transform (`spec -> real samples`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()`, or
    /// [`SpectralError::Fft`] if the underlying inverse FFT fails.
    pub fn ifft_real(&self, spec: &[Complex<F>]) -> Result<Vec<F>, SpectralError> {
        let mut out = vec![F::ZERO; self.s_total];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.ifft_real_with_stack(spec, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating forward torus transform (`real samples -> canonical tones`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()`, or
    /// [`SpectralError::Fft`] if the underlying forward FFT fails.
    pub fn fft_real(&self, samples: &[F]) -> Result<Vec<Complex<F>>, SpectralError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.tones.len()];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.fft_real_with_stack(samples, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }
}

/// Configuration for arbitrary-dimension (`D >= 1` tones) [`RealTorusPlanNd`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TorusConfigNd {
    /// Fundamental frequencies `[f_0, f_1, ..., f_{D-1}]` in Hz (all `> 0` and finite).
    pub freqs_hz: Vec<f64>,
    /// Maximum harmonic order `[H_0, H_1, ..., H_{D-1}]` per fundamental (all `>= 1`).
    pub harmonics: Vec<usize>,
    /// Multi-tone harmonic truncation rule (`Box` or `Diamond` total-order).
    pub truncation: TorusTruncation,
    /// Anti-aliasing oversampling factor (`>= 1`, typically `2` or `4`).
    pub oversample: usize,
}

impl TorusConfigNd {
    /// Construct an N-tone quasi-periodic torus configuration with oversampling factor `2`.
    #[must_use]
    pub fn new(freqs_hz: Vec<f64>, harmonics: Vec<usize>, truncation: TorusTruncation) -> Self {
        Self {
            freqs_hz,
            harmonics,
            truncation,
            oversample: 2,
        }
    }

    /// Set the anti-aliasing oversampling factor (`>= 1`).
    #[must_use]
    #[inline]
    pub const fn with_oversample(mut self, oversample: usize) -> Self {
        self.oversample = oversample;
        self
    }

    /// Set the multi-tone harmonic truncation rule.
    #[must_use]
    #[inline]
    pub const fn with_truncation(mut self, truncation: TorusTruncation) -> Self {
        self.truncation = truncation;
        self
    }
}

/// Arbitrary-dimension (`D >= 1` tones) real quasi-periodic torus Fourier transform plan
/// backed by [`RfftPlanNd`].
///
/// Supports 1-tone, 2-tone, 3-tone (e.g., LO + two RF tones), and higher-dimensional
/// Harmonic Balance collocation grids using half-spectrum Hermitian symmetry along the last axis.
#[derive(Clone, Debug)]
pub struct RealTorusPlanNd<F: Float> {
    num_dims: usize,
    base_freqs_hz: Vec<f64>,
    tones_flat: Vec<i32>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    mappings: Vec<ToneMapping>,
    grid_shape: Vec<usize>,
    s_total: usize,
    inv_s_total: F,
    spec_buf_len: usize,
    rfft: RfftPlanNd<F>,
}

/// Immutable context shared across recursive N-D torus harmonic enumeration.
#[derive(Clone, Copy)]
struct NdToneEnumCtx<'a> {
    freqs_hz: &'a [f64],
    harmonics: &'a [i32],
    truncation: TorusTruncation,
    eps: f64,
}

/// Recursively enumerate canonical N-D harmonic index vectors `k` under `Box` or `Diamond` truncation.
fn enumerate_nd_tones(
    ctx: NdToneEnumCtx<'_>,
    dim: usize,
    diamond_acc: f64,
    current: &mut Vec<i32>,
    out: &mut Vec<(f64, Vec<i32>)>,
) {
    let d_total = ctx.freqs_hz.len();

    if dim == d_total {
        if current.iter().all(|&k| k == 0) {
            return;
        }

        let f: f64 = current
            .iter()
            .zip(ctx.freqs_hz.iter())
            .map(|(&k, &f_i)| (k as f64) * f_i)
            .sum();

        let keep = if f > ctx.eps {
            true
        } else if f < -ctx.eps {
            false
        } else {
            current.iter().find(|&&k| k != 0).is_some_and(|&k| k > 0)
        };

        if keep {
            out.push((f.max(0.0), current.clone()));
        }

        return;
    }

    let h = ctx.harmonics[dim];
    let inv_h = 1.0 / (h as f64);

    for k in -h..=h {
        let next_acc = diamond_acc + (k.abs() as f64) * inv_h;

        if ctx.truncation == TorusTruncation::Diamond && next_acc > 1.0 + 1e-12 {
            continue;
        }

        current.push(k);
        enumerate_nd_tones(ctx, dim + 1, next_acc, current, out);
        current.pop();
    }
}

impl<F: Float> RealTorusPlanNd<F> {
    /// Build a real-FFT-backed arbitrary-dimension quasi-periodic torus plan.
    ///
    /// # Errors
    ///
    /// Rejects empty or mismatched `freqs_hz`/`harmonics`, non-positive/non-finite frequencies,
    /// zero harmonic orders, zero oversampling, or overflowing grid sizes.
    pub fn new(config: TorusConfigNd) -> Result<Self, SpectralError> {
        let num_dims = config.freqs_hz.len();
        if num_dims == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "TorusConfigNd requires at least 1 fundamental frequency".into(),
            });
        }

        if config.harmonics.len() != num_dims {
            return Err(SpectralError::LengthMismatch {
                expected: num_dims,
                actual: config.harmonics.len(),
            });
        }

        if config.oversample == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            });
        }

        let mut harms_i32 = Vec::with_capacity(num_dims);
        let mut f_scale = 0.0_f64;

        for (&f_hz, &h) in config.freqs_hz.iter().zip(config.harmonics.iter()) {
            if !f_hz.is_finite() || f_hz <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "all torus fundamental frequencies must be positive and finite".into(),
                });
            }

            if h == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: "all torus harmonic orders must be at least 1".into(),
                });
            }

            let hi = i32::try_from(h).map_err(|_| SpectralError::InvalidParameter {
                message: "harmonic order exceeds i32 range".into(),
            })?;

            harms_i32.push(hi);
            f_scale = f_scale.max(f_hz);
        }

        let mut raw_tones = Vec::new();
        let mut scratch_k = Vec::with_capacity(num_dims);
        let enum_ctx = NdToneEnumCtx {
            freqs_hz: &config.freqs_hz,
            harmonics: &harms_i32,
            truncation: config.truncation,
            eps: 1e-12 * f_scale,
        };

        enumerate_nd_tones(enum_ctx, 0, 0.0, &mut scratch_k, &mut raw_tones);

        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let num_tones = 1 + raw_tones.len();
        let mut tones_flat = Vec::with_capacity(num_tones * num_dims);
        let mut freqs_hz = Vec::with_capacity(num_tones);
        let mut omegas = Vec::with_capacity(num_tones);

        tones_flat.resize(num_dims, 0);
        freqs_hz.push(0.0);
        omegas.push(0.0);

        for (f, kvec) in &raw_tones {
            tones_flat.extend_from_slice(kvec);
            freqs_hz.push(*f);
            omegas.push(core::f64::consts::TAU * *f);
        }

        let mut grid_shape = Vec::with_capacity(num_dims);
        let mut s_total = 1usize;

        for &h in &config.harmonics {
            let min_s = config
                .oversample
                .checked_mul(2 * h + 1)
                .ok_or_else(|| SpectralError::InvalidParameter {
                    message: "torus grid dimension overflow".into(),
                })?
                .max(4);
            let s = next_fast_len(min_s);
            s_total = s_total
                .checked_mul(s)
                .ok_or_else(|| SpectralError::InvalidParameter {
                    message: "torus total sample count overflow".into(),
                })?;
            grid_shape.push(s);
        }

        let rfft = RfftPlanNd::<F>::new(&grid_shape)?;
        let spec_shape = rfft.spectrum_shape();
        let sc = spec_shape[num_dims - 1];
        let spec_buf_len = rfft.spectrum_len();

        let mut mappings = Vec::with_capacity(num_tones);
        mappings.push(ToneMapping::Direct(0));

        for t in 1..num_tones {
            let kvec = &tones_flat[t * num_dims..(t + 1) * num_dims];
            let mut pos_row = 0usize;
            let mut conj_row = 0usize;

            for d in 0..(num_dims - 1) {
                let sd = grid_shape[d];
                let md = kvec[d].rem_euclid(sd as i32) as usize;
                let cd = (-kvec[d]).rem_euclid(sd as i32) as usize;
                pos_row = pos_row * sd + md;
                conj_row = conj_row * sd + cd;
            }

            let k_last = kvec[num_dims - 1];
            if k_last == 0 {
                mappings.push(ToneMapping::DcCol {
                    pos_idx: pos_row * sc,
                    conj_idx: conj_row * sc,
                });
            } else if k_last > 0 {
                mappings.push(ToneMapping::Direct(pos_row * sc + (k_last as usize)));
            } else {
                mappings.push(ToneMapping::Conjugated(
                    conj_row * sc + ((-k_last) as usize),
                ));
            }
        }

        Ok(Self {
            num_dims,
            base_freqs_hz: config.freqs_hz,
            tones_flat,
            freqs_hz,
            omegas,
            mappings,
            grid_shape,
            s_total,
            inv_s_total: F::from_f64(1.0 / (s_total as f64)),
            spec_buf_len,
            rfft,
        })
    }

    /// Number of fundamental tones (dimensions `D`).
    #[must_use]
    #[inline]
    pub fn num_dims(&self) -> usize {
        self.num_dims
    }

    /// Number of canonical nonnegative tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Borrow the integer harmonic index vector `[k_0, ..., k_{D-1}]` for tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        &self.tones_flat[index * self.num_dims..(index + 1) * self.num_dims]
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Update the primary fundamental frequency `f1_hz` (`base_freqs_hz[0]`) in place,
    /// rescaling `freqs_hz` and `omegas` without reallocating FFT plans (ideal for autonomous
    /// oscillator Harmonic Balance).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `f1_hz` is not positive and finite.
    pub fn update_f1(&mut self, f1_hz: f64) -> Result<(), SpectralError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            });
        }

        self.base_freqs_hz[0] = f1_hz;
        let d = self.num_dims;
        for t in 0..self.freqs_hz.len() {
            let kvec = &self.tones_flat[t * d..(t + 1) * d];
            let f: f64 = kvec
                .iter()
                .zip(self.base_freqs_hz.iter())
                .map(|(&k, &fb)| (k as f64) * fb)
                .sum::<f64>()
                .max(0.0);
            self.freqs_hz[t] = f;
            self.omegas[t] = core::f64::consts::TAU * f;
        }

        Ok(())
    }

    /// Time/torus collocation grid dimensions `[s_0, ..., s_{D-1}]`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> &[usize] {
        &self.grid_shape
    }

    /// Total time/torus sample count `prod(grid_shape)`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.s_total
    }

    /// Scratch requirement for [`Self::ifft_real_with_stack`] and [`Self::fft_real_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let fft_req = self
            .rfft
            .forward_scratch_req()
            .or(self.rfft.inverse_scratch_req());

        StackReq::new::<Complex<F>>(self.spec_buf_len).and(fft_req)
    }

    /// Synthesize real N-D torus samples from canonical Fourier series coefficients with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()` or
    /// `out_samples.len() != self.num_samples()`, or [`SpectralError::Fft`] if `stack` is smaller
    /// than [`Self::scratch_req`] (`FftError::ScratchTooSmall`) or the underlying inverse FFT
    /// fails.
    pub fn ifft_real_with_stack(
        &self,
        spec: &[Complex<F>],
        out_samples: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if spec.len() != self.num_tones() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec.len(),
            });
        }

        if out_samples.len() != self.s_total {
            return Err(SpectralError::LengthMismatch {
                expected: self.s_total,
                actual: out_samples.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (mut half, rest) =
            stack.make_with(self.spec_buf_len, |_| Complex::new(F::ZERO, F::ZERO));
        half[0] = Complex::new(spec[0].re, F::ZERO);

        for (&v, &map) in spec[1..].iter().zip(self.mappings[1..].iter()) {
            match map {
                ToneMapping::Direct(idx) => {
                    half[idx] = v;
                }
                ToneMapping::Conjugated(conj_idx) => {
                    half[conj_idx] = Complex::new(v.re, -v.im);
                }
                ToneMapping::DcCol { pos_idx, conj_idx } => {
                    half[pos_idx] = v;
                    half[conj_idx] = Complex::new(v.re, -v.im);
                }
            }
        }

        self.rfft.inverse_with_stack(&half, out_samples, rest)?;
        Ok(())
    }

    /// Analyze real N-D torus samples into canonical Fourier series coefficients with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()` or
    /// `spec_out.len() != self.num_tones()`, or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::scratch_req`] (`FftError::ScratchTooSmall`) or the underlying forward FFT fails.
    pub fn fft_real_with_stack(
        &self,
        samples: &[F],
        spec_out: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if samples.len() != self.s_total {
            return Err(SpectralError::LengthMismatch {
                expected: self.s_total,
                actual: samples.len(),
            });
        }

        if spec_out.len() != self.num_tones() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec_out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let (mut half, rest) =
            stack.make_with(self.spec_buf_len, |_| Complex::new(F::ZERO, F::ZERO));

        self.rfft.forward_with_stack(samples, &mut half, rest)?;

        let scale = self.inv_s_total;
        spec_out[0] = Complex::new(half[0].re * scale, F::ZERO);

        for (dst, &map) in spec_out[1..].iter_mut().zip(self.mappings[1..].iter()) {
            match map {
                ToneMapping::Direct(idx) | ToneMapping::DcCol { pos_idx: idx, .. } => {
                    let z = half[idx];
                    *dst = Complex::new(z.re * scale, z.im * scale);
                }
                ToneMapping::Conjugated(conj_idx) => {
                    let z = half[conj_idx];
                    *dst = Complex::new(z.re * scale, -(z.im * scale));
                }
            }
        }

        Ok(())
    }

    /// Synthesize real N-D torus samples into `out_samples` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()` or
    /// `out_samples.len() != self.num_samples()`, or [`SpectralError::Fft`] if the underlying
    /// inverse FFT fails.
    #[inline]
    pub fn ifft_real_with(
        &self,
        spec: &[Complex<F>],
        out_samples: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.ifft_real_with_stack(spec, out_samples, stack)
    }

    /// Analyze real N-D torus samples into `spec_out` reusing a growable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()` or
    /// `spec_out.len() != self.num_tones()`, or [`SpectralError::Fft`] if the underlying forward
    /// FFT fails.
    #[inline]
    pub fn fft_real_with(
        &self,
        samples: &[F],
        spec_out: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.fft_real_with_stack(samples, spec_out, stack)
    }

    /// Convenience allocating inverse N-D torus transform (`spec -> real samples`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `spec.len() != self.num_tones()`, or
    /// [`SpectralError::Fft`] if the underlying inverse FFT fails.
    pub fn ifft_real(&self, spec: &[Complex<F>]) -> Result<Vec<F>, SpectralError> {
        let mut out = vec![F::ZERO; self.s_total];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.ifft_real_with_stack(spec, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating forward N-D torus transform (`real samples -> canonical tones`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `samples.len() != self.num_samples()`, or
    /// [`SpectralError::Fft`] if the underlying forward FFT fails.
    pub fn fft_real(&self, samples: &[F]) -> Result<Vec<Complex<F>>, SpectralError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.num_tones()];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.fft_real_with_stack(samples, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }
}
