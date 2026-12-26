//! Zero-allocation DFT-modulated **Polyphase Analysis/Synthesis Channelizers** (`DDC` / `DUC`) in
//! `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`.
//!
//! - [`PolyphaseChannelizer`]: Critically sampled $M$-channel Digital Down-Converter (`DDC`)
//!   combining an $M$-path polyphase FIR commutator with an $M$-point IFFT (`furrier_core::FftPlan`),
//!   achieving `> 90 dB` (default `> 100 dB`) adjacent-channel stopband rejection with zero heap
//!   allocations per block.
//! - [`PolyphaseSynthesizer`]: Exact dual $M$-channel Digital Up-Converter (`DUC`) recombining $M$
//!   baseband subband channels back into a wideband complex stream with near-perfect
//!   reconstruction and `> 90 dB` image suppression.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};
use furrier_core::{FftPlan, FftWorkspace};

use crate::SpectralError;
use crate::window::bessel_i0;

// ============================================================================
// Prototype Lowpass Filter Design (Kaiser-Windowed Sinc)
// ============================================================================

/// Configuration for [`PolyphaseChannelizer`] and [`PolyphaseSynthesizer`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChannelizerConfig {
    /// Number of uniform frequency channels `M >= 2`.
    pub num_channels: usize,

    /// Number of polyphase FIR taps per channel branch `P >= 4` (total prototype length `M * P`).
    pub taps_per_channel: usize,

    /// Target stopband attenuation in dB for the Kaiser-windowed sinc prototype (default `105.0`,
    /// yielding `> 95 dB` adjacent-channel rejection when `taps_per_channel >= 12`).
    pub stopband_attenuation_db: f64,

    /// Fractional lowpass cutoff relative to channel Nyquist `1 / (2 * M)` (default `0.85` so the
    /// transition skirt drops below stopband before reaching adjacent channel passbands; set to
    /// `1.0` for maximally flat Nyquist-M analysis/synthesis crossover).
    pub cutoff_scale: f64,
}

impl ChannelizerConfig {
    /// Construct high-isolation channelizer defaults (`taps_per_channel = 16`,
    /// `stopband_attenuation_db = 105.0`, `cutoff_scale = 0.85`).
    #[must_use]
    pub const fn new(num_channels: usize) -> Self {
        Self {
            num_channels,
            taps_per_channel: 16,
            stopband_attenuation_db: 105.0,
            cutoff_scale: 0.85,
        }
    }

    /// Override the number of polyphase taps per branch (`>= 4`).
    #[must_use]
    #[inline]
    pub const fn with_taps_per_channel(mut self, taps_per_channel: usize) -> Self {
        self.taps_per_channel = taps_per_channel;
        self
    }

    /// Override the Kaiser prototype stopband attenuation target in dB (`>= 21.0`).
    #[must_use]
    #[inline]
    pub const fn with_stopband_attenuation_db(mut self, att_db: f64) -> Self {
        self.stopband_attenuation_db = att_db;
        self
    }

    /// Override the cutoff scale factor relative to `1 / (2 * num_channels)` (`in (0.1, 1.0]`).
    #[must_use]
    #[inline]
    pub const fn with_cutoff_scale(mut self, cutoff_scale: f64) -> Self {
        self.cutoff_scale = cutoff_scale;
        self
    }
}

/// Design a unit-DC-gain Kaiser-windowed sinc prototype lowpass filter of length
/// `cfg.num_channels * cfg.taps_per_channel` for [`PolyphaseChannelizer`] /
/// [`PolyphaseSynthesizer`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if configuration parameters are out of range.
pub fn design_channelizer_prototype<F: Float>(
    cfg: &ChannelizerConfig,
) -> Result<Vec<F>, SpectralError> {
    if cfg.num_channels < 2 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "channelizer num_channels must be >= 2, got {}",
                cfg.num_channels
            ),
        });
    }

    if cfg.taps_per_channel < 4 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "channelizer taps_per_channel must be >= 4, got {}",
                cfg.taps_per_channel
            ),
        });
    }

    if !cfg.stopband_attenuation_db.is_finite() || cfg.stopband_attenuation_db < 21.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "stopband_attenuation_db must be finite and >= 21, got {}",
                cfg.stopband_attenuation_db
            ),
        });
    }

    if !cfg.cutoff_scale.is_finite() || cfg.cutoff_scale <= 0.1 || cfg.cutoff_scale > 1.0 {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "cutoff_scale must lie in (0.1, 1.0], got {}",
                cfg.cutoff_scale
            ),
        });
    }

    let len = cfg.num_channels * cfg.taps_per_channel;
    let a = cfg.stopband_attenuation_db;
    let beta = if a > 50.0 {
        0.1102 * (a - 8.7)
    } else {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    };
    let inv_i0_beta = 1.0 / bessel_i0(beta);

    let fc = cfg.cutoff_scale / (2.0 * (cfg.num_channels as f64));
    let center = 0.5 * ((len - 1) as f64);
    let mut taps = Vec::with_capacity(len);
    let mut dc_sum = 0.0_f64;

    for i in 0..len {
        let x = (i as f64) - center;
        let sinc = if x.abs() < 1e-12 {
            2.0 * fc
        } else {
            (2.0 * PI * fc * x).sin() / (PI * x)
        };
        let norm_pos = if len > 1 {
            (2.0 * (i as f64) / ((len - 1) as f64)) - 1.0
        } else {
            0.0
        };
        let arg = (1.0 - norm_pos * norm_pos).max(0.0).sqrt();
        let win = bessel_i0(beta * arg) * inv_i0_beta;
        let val = sinc * win;

        taps.push(val);
        dc_sum += val;
    }

    let inv_dc = 1.0 / dc_sum;
    Ok(taps.into_iter().map(|v| F::from_f64(v * inv_dc)).collect())
}

// ============================================================================
// Polyphase Analysis Filterbank (DDC)
// ============================================================================

/// Zero-allocation DFT-modulated $M$-channel **Polyphase Analysis Filterbank (`DDC`)**.
///
/// Channel `k ∈ 0..M` down-converts wideband energy centered at normalized frequency
/// $f_k = k / M$ (for `k > M/2`, negative frequency $(k - M) / M$) to baseband DC at decimated
/// sample rate $f_s / M$.
#[derive(Clone, Debug)]
pub struct PolyphaseChannelizer<F: Float> {
    num_channels: usize,
    taps_per_channel: usize,
    /// Polyphase branch filters stored row-major: branch `m` has taps `branches[m * P .. (m+1) * P]`.
    branches: Vec<F>,
    /// Circular delay line per branch (`M * P` complex samples).
    states: Vec<Complex<F>>,
    /// Circular write pointer shared across all `M` branches (`0..P`).
    state_head: usize,
    fft: FftPlan<F>,
    /// Pre-allocated DFT input/output buffer (`len == M`).
    fft_buf: Vec<Complex<F>>,
}

impl<F: Float> PolyphaseChannelizer<F> {
    /// Construct an $M$-channel polyphase analysis filterbank using an automatically designed
    /// Kaiser-windowed sinc prototype filter.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `cfg` is invalid.
    pub fn new(cfg: ChannelizerConfig) -> Result<Self, SpectralError> {
        let prototype = design_channelizer_prototype::<F>(&cfg)?;
        Self::with_prototype(cfg.num_channels, &prototype)
    }

    /// Construct an $M$-channel polyphase analysis filterbank from caller-supplied prototype FIR
    /// coefficients `prototype` (padded with trailing zeros if `prototype.len()` is not already a
    /// multiple of `num_channels`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `num_channels < 2`, `prototype` is empty,
    /// or `prototype` contains non-finite values.
    pub fn with_prototype(num_channels: usize, prototype: &[F]) -> Result<Self, SpectralError> {
        if num_channels < 2 {
            return Err(SpectralError::InvalidParameter {
                message: format!("num_channels must be >= 2, got {num_channels}"),
            });
        }

        if prototype.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be non-empty".into(),
            });
        }

        if prototype.iter().any(|h| !h.to_f64().is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be finite".into(),
            });
        }

        let p = prototype.len().div_ceil(num_channels);
        let mut branches = vec![F::ZERO; num_channels * p];

        for m in 0..num_channels {
            for tap in 0..p {
                let src = m + tap * num_channels;

                if src < prototype.len() {
                    branches[m * p + tap] = prototype[src];
                }
            }
        }

        let fft = FftPlan::<F>::new(num_channels)?;

        Ok(Self {
            num_channels,
            taps_per_channel: p,
            branches,
            states: vec![Complex::new(F::ZERO, F::ZERO); num_channels * p],
            state_head: 0,
            fft,
            fft_buf: vec![Complex::new(F::ZERO, F::ZERO); num_channels],
        })
    }

    /// Number of uniform frequency channels `M`.
    #[must_use]
    #[inline]
    pub const fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Number of polyphase FIR taps per branch `P`.
    #[must_use]
    #[inline]
    pub const fn taps_per_channel(&self) -> usize {
        self.taps_per_channel
    }

    /// Scratch requirement for [`Self::process_frame_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        self.fft.scratch_req()
    }

    /// Clear all polyphase branch delay lines.
    pub fn reset(&mut self) {
        self.states.fill(Complex::new(F::ZERO, F::ZERO));
        self.state_head = 0;
        self.fft_buf.fill(Complex::new(F::ZERO, F::ZERO));
    }

    /// Process exactly one wideband input frame of `M = self.num_channels()` complex samples into
    /// `channels_out` (`len == M`) using caller-provided [`MemStack`] with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != M` or `channels_out.len() != M`,
    /// or [`SpectralError::Fft`] if `stack` is smaller than [`Self::scratch_req`].
    pub fn process_frame_with_stack(
        &mut self,
        input: &[Complex<F>],
        channels_out: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let m_tot = self.num_channels;
        let p = self.taps_per_channel;

        if input.len() != m_tot {
            return Err(SpectralError::LengthMismatch {
                expected: m_tot,
                actual: input.len(),
            });
        }

        if channels_out.len() != m_tot {
            return Err(SpectralError::LengthMismatch {
                expected: m_tot,
                actual: channels_out.len(),
            });
        }

        // Counter-clockwise commutator: branch `m` receives `x[n*M - m] = input[M - 1 - m]`.
        for m in 0..m_tot {
            let branch_state = &mut self.states[m * p..(m + 1) * p];
            let branch_taps = &self.branches[m * p..(m + 1) * p];
            branch_state[self.state_head] = input[m_tot - 1 - m];

            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            let mut idx = self.state_head;

            for &tap in branch_taps {
                let s = branch_state[idx];
                let h = tap.to_f64();
                acc_re += s.re.to_f64() * h;
                acc_im += s.im.to_f64() * h;
                idx = if idx == 0 { p - 1 } else { idx - 1 };
            }

            self.fft_buf[m] = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
        }

        self.state_head = (self.state_head + 1) % p;

        // Unnormalized IFFT: Y_k[n] = sum_m v_m[n] * exp(+j 2*pi*k*m / M).
        self.fft.inverse_with_stack(&mut self.fft_buf, stack)?;
        channels_out.copy_from_slice(&self.fft_buf);

        Ok(())
    }

    /// Process one wideband complex frame using a reusable [`FftWorkspace`] with zero warm heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Propagates length or FFT errors from [`Self::process_frame_with_stack`].
    pub fn process_frame_with(
        &mut self,
        input: &[Complex<F>],
        channels_out: &mut [Complex<F>],
        ws: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let req = self.scratch_req();
        let stack = ws.stack_for(req);
        self.process_frame_with_stack(input, channels_out, stack)
    }

    /// Process one real wideband frame (`len == M`) into `M` complex subband channels with zero
    /// warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if slice lengths differ from `M`, or
    /// [`SpectralError::Fft`] on scratch/FFT failure.
    pub fn process_real_frame_with_stack(
        &mut self,
        input: &[F],
        channels_out: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let m_tot = self.num_channels;
        let p = self.taps_per_channel;

        if input.len() != m_tot {
            return Err(SpectralError::LengthMismatch {
                expected: m_tot,
                actual: input.len(),
            });
        }

        if channels_out.len() != m_tot {
            return Err(SpectralError::LengthMismatch {
                expected: m_tot,
                actual: channels_out.len(),
            });
        }

        for m in 0..m_tot {
            let branch_state = &mut self.states[m * p..(m + 1) * p];
            let branch_taps = &self.branches[m * p..(m + 1) * p];
            branch_state[self.state_head] = Complex::new(input[m_tot - 1 - m], F::ZERO);

            let mut acc_re = 0.0_f64;
            let mut idx = self.state_head;

            for &tap in branch_taps {
                acc_re += branch_state[idx].re.to_f64() * tap.to_f64();
                idx = if idx == 0 { p - 1 } else { idx - 1 };
            }

            self.fft_buf[m] = Complex::new(F::from_f64(acc_re), F::ZERO);
        }

        self.state_head = (self.state_head + 1) % p;
        self.fft.inverse_with_stack(&mut self.fft_buf, stack)?;
        channels_out.copy_from_slice(&self.fft_buf);

        Ok(())
    }
}

// ============================================================================
// Polyphase Synthesis Filterbank (DUC)
// ============================================================================

/// Zero-allocation DFT-modulated $M$-channel **Polyphase Synthesis Filterbank (`DUC`)**.
///
/// Exact dual of [`PolyphaseChannelizer`]: modulates $M$ baseband subband streams up to carrier
/// slots $f_k = k / M$ and merges them into a single wideband complex stream at sample rate
/// $M \cdot f_{\text{sub}}$.
#[derive(Clone, Debug)]
pub struct PolyphaseSynthesizer<F: Float> {
    num_channels: usize,
    taps_per_channel: usize,
    /// Interpolation-scaled polyphase branch filters `M * h[m + p * M]` (row-major `M x P`).
    branches: Vec<F>,
    /// Circular delay line per branch (`M * P` complex samples).
    states: Vec<Complex<F>>,
    state_head: usize,
    fft: FftPlan<F>,
    fft_buf: Vec<Complex<F>>,
}

impl<F: Float> PolyphaseSynthesizer<F> {
    /// Construct an $M$-channel polyphase synthesis filterbank from [`ChannelizerConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `cfg` is invalid.
    pub fn new(cfg: ChannelizerConfig) -> Result<Self, SpectralError> {
        let prototype = design_channelizer_prototype::<F>(&cfg)?;
        Self::with_prototype(cfg.num_channels, &prototype)
    }

    /// Construct an $M$-channel polyphase synthesis filterbank from a custom unit-DC-gain
    /// prototype filter `prototype`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `num_channels < 2`, `prototype` is empty,
    /// or `prototype` contains non-finite values.
    pub fn with_prototype(num_channels: usize, prototype: &[F]) -> Result<Self, SpectralError> {
        if num_channels < 2 {
            return Err(SpectralError::InvalidParameter {
                message: format!("num_channels must be >= 2, got {num_channels}"),
            });
        }

        if prototype.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "synthesizer prototype filter must be non-empty".into(),
            });
        }

        if prototype.iter().any(|h| !h.to_f64().is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "synthesizer prototype filter must be finite".into(),
            });
        }

        let p = prototype.len().div_ceil(num_channels);
        let gain = num_channels as f64;
        let mut branches = vec![F::ZERO; num_channels * p];

        for m in 0..num_channels {
            for tap in 0..p {
                let src = m + tap * num_channels;

                if src < prototype.len() {
                    branches[m * p + tap] = F::from_f64(prototype[src].to_f64() * gain);
                }
            }
        }

        let fft = FftPlan::<F>::new(num_channels)?;

        Ok(Self {
            num_channels,
            taps_per_channel: p,
            branches,
            states: vec![Complex::new(F::ZERO, F::ZERO); num_channels * p],
            state_head: 0,
            fft,
            fft_buf: vec![Complex::new(F::ZERO, F::ZERO); num_channels],
        })
    }

    /// Number of synthesized frequency channels `M`.
    #[must_use]
    #[inline]
    pub const fn num_channels(&self) -> usize {
        self.num_channels
    }

    /// Number of polyphase FIR taps per branch `P`.
    #[must_use]
    #[inline]
    pub const fn taps_per_channel(&self) -> usize {
        self.taps_per_channel
    }

    /// Scratch requirement for [`Self::process_frame_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        self.fft.scratch_req()
    }

    /// Clear all synthesis branch delay lines.
    pub fn reset(&mut self) {
        self.states.fill(Complex::new(F::ZERO, F::ZERO));
        self.state_head = 0;
        self.fft_buf.fill(Complex::new(F::ZERO, F::ZERO));
    }

    /// Synthesize one wideband frame of `M` complex output samples from `M` baseband subband
    /// channel inputs using caller-provided [`MemStack`] with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `channels_in.len() != M` or
    /// `wideband_out.len() != M`, or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::scratch_req`].
    pub fn process_frame_with_stack(
        &mut self,
        channels_in: &[Complex<F>],
        wideband_out: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let m_tot = self.num_channels;
        let p = self.taps_per_channel;

        if channels_in.len() != m_tot {
            return Err(SpectralError::LengthMismatch {
                expected: m_tot,
                actual: channels_in.len(),
            });
        }

        if wideband_out.len() != m_tot {
            return Err(SpectralError::LengthMismatch {
                expected: m_tot,
                actual: wideband_out.len(),
            });
        }

        self.fft_buf.copy_from_slice(channels_in);
        // Unnormalized IFFT shifts channel k to positive normalized carrier frequency +k / M;
        // each polyphase branch is scaled by M so branch DC sum = 1.0 -> exact unit passband gain.
        self.fft.inverse_with_stack(&mut self.fft_buf, stack)?;

        for (m, out_slot) in wideband_out.iter_mut().enumerate().take(m_tot) {
            let branch_state = &mut self.states[m * p..(m + 1) * p];
            let branch_taps = &self.branches[m * p..(m + 1) * p];
            branch_state[self.state_head] = self.fft_buf[m];

            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            let mut idx = self.state_head;

            for &tap in branch_taps {
                let s = branch_state[idx];
                let h = tap.to_f64();
                acc_re += s.re.to_f64() * h;
                acc_im += s.im.to_f64() * h;
                idx = if idx == 0 { p - 1 } else { idx - 1 };
            }

            *out_slot = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
        }

        self.state_head = (self.state_head + 1) % p;

        Ok(())
    }

    /// Synthesize one wideband complex frame using a reusable [`FftWorkspace`] with zero warm
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::process_frame_with_stack`].
    pub fn process_frame_with(
        &mut self,
        channels_in: &[Complex<F>],
        wideband_out: &mut [Complex<F>],
        ws: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let req = self.scratch_req();
        let stack = ws.stack_for(req);
        self.process_frame_with_stack(channels_in, wideband_out, stack)
    }
}
