//! Synchrosqueezed Short-Time Fourier Transform (`SST`) and 2D Time-Frequency
//! Reassigned Spectrograms using analytic Gaussian window derivatives.

use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::TAU;

use broomstick_complex::{Complex, Complex64};
use broomstick_core::{Elementary, Float};
use dyn_stack::{MemBuffer, MemStack};
use furrier_core::RfftPlan;

use crate::SpectralError;

/// Synchrosqueezed Short-Time Fourier Transform (`SST`) result produced by
/// [`synchrosqueezed_stft`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SynchrosqueezedReport<F> {
    /// Non-negative bin frequencies in Hz (length `freq_bins = nfft / 2 + 1`).
    pub freqs: Vec<F>,
    /// Frame center times in seconds (length `num_frames`).
    pub times: Vec<F>,
    /// Row-major synchrosqueezed complex time-frequency representation (`num_frames * freq_bins`).
    pub sst: Vec<Complex<F>>,
    /// Row-major phase-centered Gaussian STFT (`num_frames * freq_bins`).
    pub stft: Vec<Complex<F>>,
    /// Number of time frames.
    pub num_frames: usize,
    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    pub freq_bins: usize,
    /// Original time-domain signal length in samples.
    pub signal_len: usize,
}

impl<F> SynchrosqueezedReport<F> {
    /// Borrow the synchrosqueezed spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn sst_frame(&self, frame_idx: usize) -> &[Complex<F>] {
        let off = frame_idx * self.freq_bins;
        &self.sst[off..off + self.freq_bins]
    }

    /// Borrow the Gaussian STFT spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn stft_frame(&self, frame_idx: usize) -> &[Complex<F>] {
        let off = frame_idx * self.freq_bins;
        &self.stft[off..off + self.freq_bins]
    }
}

/// Time-frequency reassigned spectrogram produced by [`reassigned_spectrogram`].
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReassignedReport<F> {
    /// Non-negative bin frequencies in Hz (length `freq_bins = nfft / 2 + 1`).
    pub freqs: Vec<F>,
    /// Frame center times in seconds (length `num_frames`).
    pub times: Vec<F>,
    /// Row-major reassigned squared-magnitude power grid (`num_frames * freq_bins`).
    pub power: Vec<F>,
    /// Number of time frames.
    pub num_frames: usize,
    /// Number of Hermitian frequency bins per frame (`nfft / 2 + 1`).
    pub freq_bins: usize,
}

impl<F> ReassignedReport<F> {
    /// Borrow the reassigned power spectrum of frame `frame_idx` (`0 <= frame_idx < self.num_frames`).
    #[must_use]
    #[inline]
    pub fn frame(&self, frame_idx: usize) -> &[F] {
        let off = frame_idx * self.freq_bins;
        &self.power[off..off + self.freq_bins]
    }
}

/// Shared parameter validation and grid setup for Gaussian-window STFT reassignment methods.
struct ReassignSetup {
    nfft: usize,
    freq_bins: usize,
    pad: usize,
    num_frames: usize,
    tau_center: f64,
    sigma: f64,
    fs: f64,
    thresh: f64,
}

fn validate_reassign_params<F: Float>(
    signal_len: usize,
    sample_rate_hz: F,
    window_len: usize,
    hop_len: usize,
    nfft: Option<usize>,
    threshold: F,
) -> Result<ReassignSetup, SpectralError> {
    if signal_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "input signal must be non-empty".into(),
        });
    }

    let fs = sample_rate_hz.to_f64();

    if !fs.is_finite() || fs <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    if window_len == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "window_len must be at least 1".into(),
        });
    }

    if hop_len == 0 || hop_len > window_len {
        return Err(SpectralError::InvalidParameter {
            message: "hop_len must satisfy 1 <= hop_len <= window_len".into(),
        });
    }

    let nfft_val = nfft.unwrap_or(window_len);

    if nfft_val < window_len {
        return Err(SpectralError::InvalidParameter {
            message: "nfft must be >= window_len".into(),
        });
    }

    let thresh = threshold.to_f64();

    if !thresh.is_finite() || thresh < 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "threshold must be finite and non-negative".into(),
        });
    }

    let pad = window_len / 2;
    let padded_len = signal_len + 2 * pad;
    let num_frames = if padded_len <= window_len {
        1
    } else {
        (padded_len - window_len).div_ceil(hop_len) + 1
    };

    Ok(ReassignSetup {
        nfft: nfft_val,
        freq_bins: nfft_val / 2 + 1,
        pad,
        num_frames,
        tau_center: 0.5 * ((window_len - 1) as f64),
        sigma: (window_len as f64) / 6.0,
        fs,
        thresh,
    })
}

/// Compute the Synchrosqueezed Short-Time Fourier Transform (`SST`) of `signal`.
///
/// Uses a smooth Gaussian analysis window `g(t) = exp(-t^2 / (2 * sigma^2))` with
/// `sigma = window_len / 6` and its exact analytic derivative `g'(t) = -(t / sigma^2) * g(t)`.
/// For every time-frequency bin with `|S_g(m, k)| > threshold`, estimates the instantaneous
/// frequency `f_hat = f_k - (fs / (2 * pi)) * Im(S_{g'}(m, k) / S_g(m, k))` and squeezes the
/// phase-centered STFT coefficient into the nearest frequency bin `round(f_hat / df)`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `sample_rate_hz` is
/// non-positive or non-finite, `window_len == 0`, `hop_len == 0 || hop_len > window_len`,
/// `nfft < window_len`, or `threshold` is negative or non-finite, or [`SpectralError::Fft`]
/// if the underlying FFT fails.
pub fn synchrosqueezed_stft<F: Float>(
    signal: &[F],
    sample_rate_hz: F,
    window_len: usize,
    hop_len: usize,
    nfft: Option<usize>,
    threshold: F,
) -> Result<SynchrosqueezedReport<F>, SpectralError> {
    let setup = validate_reassign_params(
        signal.len(),
        sample_rate_hz,
        window_len,
        hop_len,
        nfft,
        threshold,
    )?;

    let inv_sigma_sq = 1.0 / (setup.sigma * setup.sigma);
    let mut g_win = Vec::with_capacity(window_len);
    let mut dg_win = Vec::with_capacity(window_len);

    for i in 0..window_len {
        let tau = (i as f64) - setup.tau_center;
        let g = Elementary::exp(-0.5 * tau * tau * inv_sigma_sq);

        g_win.push(g);
        dg_win.push(-tau * inv_sigma_sq * g);
    }

    // Phase-centering factors `exp(+i * 2*pi*k * tau_center / nfft)` align neighboring bins
    // in phase so synchrosqueezed accumulation sums constructively.
    let mut center_phase = Vec::with_capacity(setup.freq_bins);

    for k in 0..setup.freq_bins {
        let angle = TAU * (k as f64) * setup.tau_center / (setup.nfft as f64);
        let (s, c) = Elementary::sin_cos(angle);
        center_phase.push(Complex64::new(c, s));
    }

    let rfft = RfftPlan::<f64>::new(setup.nfft)?;
    let mut mem = MemBuffer::new(rfft.forward_scratch_req());

    let mut frame_g = vec![0.0_f64; setup.nfft];
    let mut frame_dg = vec![0.0_f64; setup.nfft];
    let mut spec_g = vec![Complex64::ZERO; setup.freq_bins];
    let mut spec_dg = vec![Complex64::ZERO; setup.freq_bins];

    let total_bins = setup.num_frames * setup.freq_bins;
    let mut stft_out = vec![Complex::new(F::ZERO, F::ZERO); total_bins];
    let mut sst64 = vec![Complex64::ZERO; total_bins];
    let nfft_over_tau = (setup.nfft as f64) / TAU;
    let max_bin_f = setup.freq_bins as f64;

    for m in 0..setup.num_frames {
        let start = m * hop_len;
        frame_g.fill(0.0);
        frame_dg.fill(0.0);

        for (i, ((dst_g, dst_dg), (&gw, &dgw))) in frame_g
            .iter_mut()
            .zip(frame_dg.iter_mut())
            .zip(g_win.iter().zip(dg_win.iter()))
            .enumerate()
        {
            let p_idx = start + i;
            let sample = if p_idx >= setup.pad && (p_idx - setup.pad) < signal.len() {
                signal[p_idx - setup.pad].to_f64()
            } else {
                0.0
            };

            *dst_g = sample * gw;
            *dst_dg = sample * dgw;
        }

        rfft.forward_with_stack(&frame_g, &mut spec_g, MemStack::new(&mut mem))?;
        rfft.forward_with_stack(&frame_dg, &mut spec_dg, MemStack::new(&mut mem))?;

        let row_off = m * setup.freq_bins;

        for k in 0..setup.freq_bins {
            let sg = spec_g[k];
            let ph = center_phase[k];
            let vg = Complex64::new(sg.re * ph.re - sg.im * ph.im, sg.re * ph.im + sg.im * ph.re);

            stft_out[row_off + k] = Complex::new(F::from_f64(vg.re), F::from_f64(vg.im));

            let mag_sq = sg.re * sg.re + sg.im * sg.im;

            if mag_sq <= 0.0 || Elementary::sqrt(mag_sq) <= setup.thresh {
                continue;
            }

            let sdg = spec_dg[k];
            let im_ratio = (sdg.im * sg.re - sdg.re * sg.im) / mag_sq;
            let k_hat_f = (k as f64) - nfft_over_tau * im_ratio;

            if k_hat_f.is_finite() {
                let k_hat_r = Float::round(k_hat_f);

                if k_hat_r >= 0.0 && k_hat_r < max_bin_f {
                    let dst = &mut sst64[row_off + (k_hat_r as usize)];
                    dst.re += vg.re;
                    dst.im += vg.im;
                }
            }
        }
    }

    let df = setup.fs / (setup.nfft as f64);
    let freqs: Vec<F> = (0..setup.freq_bins)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    let times: Vec<F> = (0..setup.num_frames)
        .map(|m| {
            let center_sample = ((m * hop_len) as f64) + setup.tau_center - (setup.pad as f64);
            F::from_f64(center_sample / setup.fs)
        })
        .collect();

    let sst: Vec<Complex<F>> = sst64
        .into_iter()
        .map(|z| Complex::new(F::from_f64(z.re), F::from_f64(z.im)))
        .collect();

    Ok(SynchrosqueezedReport {
        freqs,
        times,
        sst,
        stft: stft_out,
        num_frames: setup.num_frames,
        freq_bins: setup.freq_bins,
        signal_len: signal.len(),
    })
}

/// Compute the 2D time-frequency reassigned spectrogram of `signal`.
///
/// Evaluates the Gaussian STFT `S_g` together with the time-ramped STFT `S_{t g}` (and the
/// Gaussian derivative STFT `S_{g'} = -(1 / sigma^2) * S_{t g}`) to estimate both reassigned
/// frequency `f_hat = f_k - (fs / (2 * pi)) * Im(S_{g'} / S_g)` and reassigned time
/// `t_hat = t_m + (1 / fs) * Re(S_{t g} / S_g)`, scattering power `|S_g(m, k)|^2` onto the
/// sharpened `(m_hat, k_hat)` bin whenever `|S_g(m, k)| > threshold`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty, `sample_rate_hz` is
/// non-positive or non-finite, `window_len == 0`, `hop_len == 0 || hop_len > window_len`,
/// `nfft < window_len`, or `threshold` is negative or non-finite, or [`SpectralError::Fft`]
/// if the underlying FFT fails.
pub fn reassigned_spectrogram<F: Float>(
    signal: &[F],
    sample_rate_hz: F,
    window_len: usize,
    hop_len: usize,
    nfft: Option<usize>,
    threshold: F,
) -> Result<ReassignedReport<F>, SpectralError> {
    let setup = validate_reassign_params(
        signal.len(),
        sample_rate_hz,
        window_len,
        hop_len,
        nfft,
        threshold,
    )?;

    let inv_sigma_sq = 1.0 / (setup.sigma * setup.sigma);
    let mut g_win = Vec::with_capacity(window_len);
    let mut tg_win = Vec::with_capacity(window_len);

    for i in 0..window_len {
        let tau = (i as f64) - setup.tau_center;
        let g = Elementary::exp(-0.5 * tau * tau * inv_sigma_sq);

        g_win.push(g);
        tg_win.push(tau * g);
    }

    let rfft = RfftPlan::<f64>::new(setup.nfft)?;
    let mut mem = MemBuffer::new(rfft.forward_scratch_req());

    let mut frame_g = vec![0.0_f64; setup.nfft];
    let mut frame_tg = vec![0.0_f64; setup.nfft];
    let mut spec_g = vec![Complex64::ZERO; setup.freq_bins];
    let mut spec_tg = vec![Complex64::ZERO; setup.freq_bins];

    let mut power64 = vec![0.0_f64; setup.num_frames * setup.freq_bins];
    let nfft_over_tau = (setup.nfft as f64) / TAU;
    let inv_hop = 1.0 / (hop_len as f64);
    let max_bin_f = setup.freq_bins as f64;
    let max_frame_f = setup.num_frames as f64;

    for m in 0..setup.num_frames {
        let start = m * hop_len;
        frame_g.fill(0.0);
        frame_tg.fill(0.0);

        for (i, ((dst_g, dst_tg), (&gw, &tgw))) in frame_g
            .iter_mut()
            .zip(frame_tg.iter_mut())
            .zip(g_win.iter().zip(tg_win.iter()))
            .enumerate()
        {
            let p_idx = start + i;
            let sample = if p_idx >= setup.pad && (p_idx - setup.pad) < signal.len() {
                signal[p_idx - setup.pad].to_f64()
            } else {
                0.0
            };

            *dst_g = sample * gw;
            *dst_tg = sample * tgw;
        }

        rfft.forward_with_stack(&frame_g, &mut spec_g, MemStack::new(&mut mem))?;
        rfft.forward_with_stack(&frame_tg, &mut spec_tg, MemStack::new(&mut mem))?;

        for k in 0..setup.freq_bins {
            let sg = spec_g[k];
            let mag_sq = sg.re * sg.re + sg.im * sg.im;

            if mag_sq <= 0.0 || Elementary::sqrt(mag_sq) <= setup.thresh {
                continue;
            }

            let stg = spec_tg[k];

            // For a Gaussian window, `g'(tau) = -(1 / sigma^2) * tau * g(tau)`,
            // so `Im(S_{g'} / S_g) = -(1 / sigma^2) * Im(S_{t g} / S_g)`.
            let re_tg_ratio = (stg.re * sg.re + stg.im * sg.im) / mag_sq;
            let im_tg_ratio = (stg.im * sg.re - stg.re * sg.im) / mag_sq;
            let im_dg_ratio = -inv_sigma_sq * im_tg_ratio;

            let k_hat_f = (k as f64) - nfft_over_tau * im_dg_ratio;
            let m_hat_f = (m as f64) + re_tg_ratio * inv_hop;

            if k_hat_f.is_finite() && m_hat_f.is_finite() {
                let k_hat_r = Float::round(k_hat_f);
                let m_hat_r = Float::round(m_hat_f);

                if k_hat_r >= 0.0 && k_hat_r < max_bin_f && m_hat_r >= 0.0 && m_hat_r < max_frame_f
                {
                    power64[(m_hat_r as usize) * setup.freq_bins + (k_hat_r as usize)] += mag_sq;
                }
            }
        }
    }

    let df = setup.fs / (setup.nfft as f64);
    let freqs: Vec<F> = (0..setup.freq_bins)
        .map(|k| F::from_f64((k as f64) * df))
        .collect();

    let times: Vec<F> = (0..setup.num_frames)
        .map(|m| {
            let center_sample = ((m * hop_len) as f64) + setup.tau_center - (setup.pad as f64);
            F::from_f64(center_sample / setup.fs)
        })
        .collect();

    let power: Vec<F> = power64.into_iter().map(F::from_f64).collect();

    Ok(ReassignedReport {
        freqs,
        times,
        power,
        num_frames: setup.num_frames,
        freq_bins: setup.freq_bins,
    })
}
