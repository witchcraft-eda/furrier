//! Stateful streaming spectral estimators and real-time partitioned convolution:
//!
//! - [`StreamingWelch`]: incremental chunk-by-chunk Welch PSD accumulator matching [`WelchPlan`].
//! - [`StreamingStft`] & [`StreamingIstft`]: incremental STFT analysis and overlap-add synthesis.
//! - [`PartitionedConvolver`]: uniform-partitioned overlap-save (`UPOLS`) real-time block convolver
//!   delivering fixed `block_size`-sample latency for arbitrarily long impulse responses.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};
use furrier_core::{FftWorkspace, RfftPlan, next_fast_len};

use crate::psd::{
    PsdReport, SpectrumScaling, WelchOptions, WelchPlan, accumulate_segment_power_soa,
    build_psd_freqs,
};
use crate::stft::{StftOptions, StftPlan};
use crate::{SpectralError, check_stack};

/// Internal `Clone`-friendly wrapper around a pre-allocated [`FftWorkspace`] so streaming
/// analyzers perform zero per-block heap allocations even in their workspace-free convenience
/// methods.
#[derive(Debug)]
struct InternalWorkspace(FftWorkspace);

impl InternalWorkspace {
    fn with_req(req: StackReq) -> Self {
        Self(FftWorkspace::with_req(req))
    }
}

impl Clone for InternalWorkspace {
    fn clone(&self) -> Self {
        let cap = self.0.capacity_bytes();
        if cap == 0 {
            Self(FftWorkspace::new())
        } else {
            Self(FftWorkspace::with_req(StackReq::new::<u8>(cap)))
        }
    }
}

// ============================================================================
// Streaming Welch PSD
// ============================================================================

/// Incremental chunk-by-chunk Welch PSD accumulator.
///
/// Feed arbitrarily sized sample chunks via [`Self::push`], inspect intermediate PSDs via
/// [`Self::snapshot`], or finalize via [`Self::finish`]. Produces results matching offline
/// [`WelchPlan::welch`] regardless of how the input stream is chunked.
///
/// ```rust
/// use furrier_spectral::{StreamingWelch, WelchOptions};
///
/// let mut sw = StreamingWelch::<f64>::new(WelchOptions::new(64)).unwrap();
/// let signal: Vec<f64> = (0..256).map(|i| (i as f64 * 0.25).sin()).collect();
/// for chunk in signal.chunks(37) {
///     sw.push(chunk).unwrap();
/// }
/// let psd = sw.finish(1024.0).unwrap();
/// assert_eq!(psd.segments, 7);
/// ```
#[derive(Clone, Debug)]
pub struct StreamingWelch<F: Float> {
    plan: WelchPlan<F>,
    pending: Vec<F>,
    seg_scratch: Vec<F>,
    windowed: Vec<F>,
    half_spec: Vec<Complex<F>>,
    accum_sum: Vec<f64>,
    accum_comp: Vec<f64>,
    ws: InternalWorkspace,
    segments: usize,
}

impl<F: Float> StreamingWelch<F> {
    /// Construct a streaming Welch estimator from `opts`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `opts` has invalid `segment_len`, `overlap`,
    /// `nfft`, or `window` parameters, or [`SpectralError::Fft`] if FFT planning fails.
    pub fn new(opts: WelchOptions) -> Result<Self, SpectralError> {
        Ok(Self::from_plan(WelchPlan::new(opts)?))
    }

    /// Construct a streaming Welch estimator reusing an existing [`WelchPlan`].
    #[must_use]
    pub fn from_plan(plan: WelchPlan<F>) -> Self {
        let bins = plan.bins();
        let n_seg = plan.options().segment_len;
        let nfft = plan.nfft();
        let spec_len = plan.rfft_spectrum_len();

        let req = plan.segment_plan().rfft.forward_scratch_req();

        Self {
            plan,
            pending: Vec::with_capacity(n_seg),
            seg_scratch: vec![F::ZERO; n_seg],
            windowed: vec![F::ZERO; nfft],
            half_spec: vec![Complex::new(F::ZERO, F::ZERO); spec_len],
            accum_sum: vec![0.0_f64; bins],
            accum_comp: vec![0.0_f64; bins],
            ws: InternalWorkspace::with_req(req),
            segments: 0,
        }
    }

    /// Borrow the underlying [`WelchPlan`].
    #[must_use]
    #[inline]
    pub fn plan(&self) -> &WelchPlan<F> {
        &self.plan
    }

    /// Number of complete overlapping segments accumulated so far.
    #[must_use]
    #[inline]
    pub fn segments(&self) -> usize {
        self.segments
    }

    /// Number of unconsumed samples currently buffered waiting for the next segment.
    #[must_use]
    #[inline]
    pub fn buffered_samples(&self) -> usize {
        self.pending.len()
    }

    /// Clear all accumulated segments and buffered samples while keeping allocated storage.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.accum_sum.fill(0.0);
        self.accum_comp.fill(0.0);
        self.segments = 0;
    }

    fn process_segment(&mut self, seg: &[F], ws: &mut FftWorkspace) -> Result<(), SpectralError> {
        let opts = self.plan.options();
        let seg_plan = self.plan.segment_plan();
        let req = seg_plan.rfft.forward_scratch_req();
        let stack = ws.stack_for(req);

        accumulate_segment_power_soa(
            seg,
            self.plan.window(),
            opts.detrend,
            seg_plan,
            &mut self.windowed,
            &mut self.half_spec,
            stack,
            &mut self.accum_sum,
            &mut self.accum_comp,
        )?;

        self.segments += 1;
        Ok(())
    }

    /// Ingest a chunk of samples using caller-owned `workspace` (zero warm scratch allocations),
    /// returning the number of segments processed during this call.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying segment FFT fails.
    pub fn push_with_workspace(
        &mut self,
        samples: &[F],
        workspace: &mut FftWorkspace,
    ) -> Result<usize, SpectralError> {
        if samples.is_empty() {
            return Ok(0);
        }

        let opts = self.plan.options();
        let n_seg = opts.segment_len;
        let step = n_seg - opts.overlap;
        let p0 = self.pending.len();
        let total_avail = p0 + samples.len();

        if total_avail < n_seg {
            self.pending.extend_from_slice(samples);
            return Ok(0);
        }

        let mut processed = 0usize;
        let mut s = 0usize;

        // Process only the boundary segments straddling `self.pending` and `samples`, then drop
        // `pending` immediately so all interior segments run zero-copy directly over `samples`.
        if p0 > 0 {
            while s < p0 && s + n_seg <= total_avail {
                let from_pending = p0 - s;
                let from_samples = n_seg - from_pending;

                let mut seg = core::mem::take(&mut self.seg_scratch);
                seg[..from_pending].copy_from_slice(&self.pending[s..p0]);
                seg[from_pending..n_seg].copy_from_slice(&samples[..from_samples]);

                let res = self.process_segment(&seg, workspace);
                self.seg_scratch = seg;
                res?;

                processed += 1;
                s += step;
            }

            if s < p0 {
                self.pending.drain(..s);
                self.pending.extend_from_slice(samples);
                return Ok(processed);
            }

            self.pending.clear();
        }

        // Fast zero-copy path directly across the incoming slice.
        let mut pos = s - p0;
        while pos + n_seg <= samples.len() {
            self.process_segment(&samples[pos..pos + n_seg], workspace)?;
            processed += 1;
            pos += step;
        }

        // Keep any remaining tail (< n_seg) in `pending` for the next chunk.
        if pos < samples.len() {
            self.pending.extend_from_slice(&samples[pos..]);
        }

        Ok(processed)
    }

    /// Ingest a chunk of samples, accumulating every newly completed segment and returning
    /// the number of segments processed during this call.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying segment FFT fails.
    pub fn push(&mut self, samples: &[F]) -> Result<usize, SpectralError> {
        if samples.is_empty() {
            return Ok(0);
        }

        let mut ws = core::mem::take(&mut self.ws.0);
        let res = self.push_with_workspace(samples, &mut ws);
        self.ws.0 = ws;
        res
    }

    /// Compute a non-destructive [`PsdReport`] from the segments accumulated so far.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz <= 0`, non-finite, or
    /// zero complete segments have been accumulated yet.
    pub fn snapshot(&self, sample_rate_hz: F) -> Result<PsdReport<F>, SpectralError> {
        if !sample_rate_hz.is_finite() || sample_rate_hz <= F::ZERO {
            return Err(SpectralError::InvalidParameter {
                message: "sample_rate_hz must be positive and finite".into(),
            });
        }

        if self.segments == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "StreamingWelch has not accumulated any complete segments yet".into(),
            });
        }

        let opts = self.plan.options();
        let n_seg = opts.segment_len;
        let nfft = self.plan.nfft();
        let fs = sample_rate_hz.to_f64();
        let win = self.plan.window();

        let denom = match opts.scaling {
            SpectrumScaling::Density => fs * win.power_sum(),
            SpectrumScaling::Power => {
                let s = win.sum();
                s * s
            }
        };

        let inv_scale = 1.0 / (denom * (self.segments as f64));
        let values: Vec<F> = self
            .accum_sum
            .iter()
            .zip(self.accum_comp.iter())
            .map(|(&sum, &comp)| F::from_f64((sum + comp) * inv_scale))
            .collect();

        let freqs = build_psd_freqs(nfft, sample_rate_hz, opts.sides);
        let df = F::from_f64(fs / (nfft as f64));
        let enbw_hz = F::from_f64(win.enbw() * fs / (n_seg as f64));

        Ok(PsdReport {
            freqs,
            values,
            df,
            enbw_hz,
            segments: self.segments,
            nfft,
            scaling: opts.scaling,
            sides: opts.sides,
        })
    }

    /// Consume the accumulator and return the final [`PsdReport`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `sample_rate_hz` is non-positive or
    /// non-finite, or if zero complete segments have been accumulated yet.
    pub fn finish(self, sample_rate_hz: F) -> Result<PsdReport<F>, SpectralError> {
        self.snapshot(sample_rate_hz)
    }
}

// ============================================================================
// Streaming STFT & ISTFT
// ============================================================================

/// Incremental chunk-by-chunk Short-Time Fourier Transform (`STFT`) analyzer.
///
/// Mirrors [`StftPlan::stft`] framing (including optional centered zero-padding when
/// `opts.center == true`). Call [`Self::push_with`] or [`Self::push`] as chunks arrive,
/// and [`Self::flush_with`] / [`Self::flush`] at end-of-stream.
#[derive(Clone, Debug)]
pub struct StreamingStft<F: Float> {
    plan: StftPlan<F>,
    pending: Vec<F>,
    frame_buf: Vec<F>,
    spec_buf: Vec<Complex<F>>,
    ws: InternalWorkspace,
    frames_emitted: usize,
    total_samples: usize,
}

impl<F: Float> StreamingStft<F> {
    /// Construct a streaming STFT analyzer from `opts`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `opts` has invalid `window_len`, `hop_len`,
    /// `nfft`, or `window` parameters, or [`SpectralError::Fft`] if FFT planning fails.
    pub fn new(opts: StftOptions) -> Result<Self, SpectralError> {
        Ok(Self::from_plan(StftPlan::new(opts)?))
    }

    /// Construct a streaming STFT analyzer from an existing [`StftPlan`].
    #[must_use]
    pub fn from_plan(plan: StftPlan<F>) -> Self {
        let opts = plan.options();
        let pad = if opts.center { opts.window_len / 2 } else { 0 };
        let mut pending = Vec::with_capacity(opts.window_len + pad);
        pending.resize(pad, F::ZERO);

        let req = plan.rfft().forward_scratch_req();

        Self {
            frame_buf: vec![F::ZERO; plan.nfft()],
            spec_buf: vec![Complex::new(F::ZERO, F::ZERO); plan.freq_bins()],
            ws: InternalWorkspace::with_req(req),
            plan,
            pending,
            frames_emitted: 0,
            total_samples: 0,
        }
    }

    /// Borrow the underlying [`StftPlan`].
    #[must_use]
    #[inline]
    pub fn plan(&self) -> &StftPlan<F> {
        &self.plan
    }

    /// Number of STFT frames emitted so far.
    #[must_use]
    #[inline]
    pub fn frames_emitted(&self) -> usize {
        self.frames_emitted
    }

    /// Total number of real input samples ingested so far.
    #[must_use]
    #[inline]
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    /// Reset stream state back to the beginning (restoring leading center padding if enabled).
    pub fn reset(&mut self) {
        let opts = self.plan.options();
        let pad = if opts.center { opts.window_len / 2 } else { 0 };

        self.pending.clear();
        self.pending.resize(pad, F::ZERO);
        self.frames_emitted = 0;
        self.total_samples = 0;
    }

    fn emit_ready_frames<G>(
        &mut self,
        ws: &mut FftWorkspace,
        on_frame: &mut G,
    ) -> Result<usize, SpectralError>
    where
        G: FnMut(&[Complex<F>]),
    {
        let opts = self.plan.options();
        let win_len = opts.window_len;
        let hop = opts.hop_len;
        let w = self.plan.window().as_slice();
        let mut emitted = 0usize;
        let mut pos = 0usize;

        while pos + win_len <= self.pending.len() {
            for (dst, (&x, &wi)) in self.frame_buf[..win_len]
                .iter_mut()
                .zip(self.pending[pos..pos + win_len].iter().zip(w.iter()))
            {
                *dst = x * wi;
            }

            for slot in &mut self.frame_buf[win_len..] {
                *slot = F::ZERO;
            }

            self.plan
                .rfft()
                .forward_with(&self.frame_buf, &mut self.spec_buf, ws)?;
            on_frame(&self.spec_buf);

            pos += hop;
            self.frames_emitted += 1;
            emitted += 1;
        }

        if pos > 0 {
            let drain_len = pos.min(self.pending.len());
            self.pending.drain(..drain_len);
        }

        Ok(emitted)
    }

    /// Ingest `samples` and invoke `on_frame` for each newly completed STFT frame, reusing
    /// caller-owned `workspace` with zero per-call heap scratch allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying forward FFT fails.
    pub fn push_with_workspace<G>(
        &mut self,
        samples: &[F],
        workspace: &mut FftWorkspace,
        mut on_frame: G,
    ) -> Result<usize, SpectralError>
    where
        G: FnMut(&[Complex<F>]),
    {
        if samples.is_empty() {
            return Ok(0);
        }

        self.total_samples += samples.len();

        let opts = self.plan.options();
        let win_len = opts.window_len;
        let hop = opts.hop_len;
        let p0 = self.pending.len();
        let total_avail = p0 + samples.len();

        if total_avail < win_len {
            self.pending.extend_from_slice(samples);
            return Ok(0);
        }

        let w = self.plan.window().as_slice();
        let mut emitted = 0usize;
        let mut s = 0usize;

        // Emit frames straddling `self.pending` and `samples` without copying the full chunk.
        if p0 > 0 {
            while s < p0 && s + win_len <= total_avail {
                let from_pending = p0 - s;
                let from_samples = win_len - from_pending;

                for (dst, (&x, &wi)) in self.frame_buf[..from_pending]
                    .iter_mut()
                    .zip(self.pending[s..p0].iter().zip(w[..from_pending].iter()))
                {
                    *dst = x * wi;
                }

                for (dst, (&x, &wi)) in self.frame_buf[from_pending..win_len].iter_mut().zip(
                    samples[..from_samples]
                        .iter()
                        .zip(w[from_pending..win_len].iter()),
                ) {
                    *dst = x * wi;
                }

                self.frame_buf[win_len..].fill(F::ZERO);
                self.plan
                    .rfft()
                    .forward_with(&self.frame_buf, &mut self.spec_buf, workspace)?;
                on_frame(&self.spec_buf);

                self.frames_emitted += 1;
                emitted += 1;
                s += hop;
            }

            if s < p0 {
                self.pending.drain(..s);
                self.pending.extend_from_slice(samples);
                return Ok(emitted);
            }

            self.pending.clear();
        }

        // Fast zero-copy path directly across `samples`.
        let mut pos = s - p0;
        while pos + win_len <= samples.len() {
            for (dst, (&x, &wi)) in self.frame_buf[..win_len]
                .iter_mut()
                .zip(samples[pos..pos + win_len].iter().zip(w.iter()))
            {
                *dst = x * wi;
            }

            self.frame_buf[win_len..].fill(F::ZERO);
            self.plan
                .rfft()
                .forward_with(&self.frame_buf, &mut self.spec_buf, workspace)?;
            on_frame(&self.spec_buf);

            self.frames_emitted += 1;
            emitted += 1;
            pos += hop;
        }

        if pos < samples.len() {
            self.pending.extend_from_slice(&samples[pos..]);
        }

        Ok(emitted)
    }

    /// Ingest `samples` and invoke `on_frame` for each newly completed STFT frame.
    /// Returns the number of frames emitted during this call.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying forward FFT fails.
    pub fn push_with<G>(&mut self, samples: &[F], on_frame: G) -> Result<usize, SpectralError>
    where
        G: FnMut(&[Complex<F>]),
    {
        let mut ws = core::mem::take(&mut self.ws.0);
        let res = self.push_with_workspace(samples, &mut ws, on_frame);
        self.ws.0 = ws;
        res
    }

    /// Ingest `samples` and return all newly completed frames as owned vectors.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying forward FFT fails.
    pub fn push(&mut self, samples: &[F]) -> Result<Vec<Vec<Complex<F>>>, SpectralError> {
        let mut out = Vec::new();
        self.push_with(samples, |frame| out.push(frame.to_vec()))?;
        Ok(out)
    }

    /// Flush end-of-stream boundary frames using a reusable `workspace` so total emitted
    /// frames match [`StftPlan::frame_count`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying forward FFT fails.
    pub fn flush_with_workspace<G>(
        &mut self,
        workspace: &mut FftWorkspace,
        mut on_frame: G,
    ) -> Result<usize, SpectralError>
    where
        G: FnMut(&[Complex<F>]),
    {
        let opts = self.plan.options();
        let win_len = opts.window_len;
        let hop = opts.hop_len;
        let pad = if opts.center { win_len / 2 } else { 0 };

        if pad > 0 {
            self.pending.resize(self.pending.len() + pad, F::ZERO);
        }

        let target_frames = self.plan.frame_count(self.total_samples);
        let remaining_frames = target_frames.saturating_sub(self.frames_emitted);

        if remaining_frames > 0 {
            let needed_len = (remaining_frames - 1) * hop + win_len;
            if self.pending.len() < needed_len {
                self.pending.resize(needed_len, F::ZERO);
            }
        }

        let mut emitted = 0usize;

        while self.frames_emitted < target_frames {
            let n = self.emit_ready_frames(workspace, &mut on_frame)?;
            if n == 0 {
                break;
            }
            emitted += n;
        }

        self.reset();
        Ok(emitted)
    }

    /// Flush end-of-stream boundary frames so total emitted frames match [`StftPlan::frame_count`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying forward FFT fails.
    pub fn flush_with<G>(&mut self, on_frame: G) -> Result<usize, SpectralError>
    where
        G: FnMut(&[Complex<F>]),
    {
        let mut ws = core::mem::take(&mut self.ws.0);
        let res = self.flush_with_workspace(&mut ws, on_frame);
        self.ws.0 = ws;
        res
    }

    /// Flush end-of-stream frames and return them as owned vectors.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying forward FFT fails.
    pub fn flush(&mut self) -> Result<Vec<Vec<Complex<F>>>, SpectralError> {
        let mut out = Vec::new();
        self.flush_with(|frame| out.push(frame.to_vec()))?;
        Ok(out)
    }
}

/// Incremental weighted overlap-add Inverse STFT (`ISTFT`) synthesizer.
///
/// Consumes frequency frames via [`Self::push_frame`] and emits reconstructed real-domain
/// samples hop-by-hop, automatically handling NOLA normalization and centered boundary trimming.
#[derive(Clone, Debug)]
pub struct StreamingIstft<F: Float> {
    plan: StftPlan<F>,
    ola_signal: Vec<f64>,
    ola_weight: Vec<f64>,
    time_buf: Vec<F>,
    ws: InternalWorkspace,
    trim_remaining: usize,
    frames_pushed: usize,
}

impl<F: Float> StreamingIstft<F> {
    /// Construct a streaming ISTFT synthesizer from `opts`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `opts` has invalid `window_len`, `hop_len`,
    /// `nfft`, or `window` parameters, or [`SpectralError::Fft`] if FFT planning fails.
    pub fn new(opts: StftOptions) -> Result<Self, SpectralError> {
        Ok(Self::from_plan(StftPlan::new(opts)?))
    }

    /// Construct a streaming ISTFT synthesizer from an existing [`StftPlan`].
    #[must_use]
    pub fn from_plan(plan: StftPlan<F>) -> Self {
        let opts = plan.options();
        let win_len = opts.window_len;
        let pad = if opts.center { win_len / 2 } else { 0 };

        let req = plan.rfft().inverse_scratch_req();

        Self {
            ola_signal: vec![0.0_f64; win_len],
            ola_weight: vec![0.0_f64; win_len],
            time_buf: vec![F::ZERO; plan.nfft()],
            ws: InternalWorkspace::with_req(req),
            plan,
            trim_remaining: pad,
            frames_pushed: 0,
        }
    }

    /// Borrow the underlying [`StftPlan`].
    #[must_use]
    #[inline]
    pub fn plan(&self) -> &StftPlan<F> {
        &self.plan
    }

    /// Reset internal overlap-add state for a fresh stream.
    pub fn reset(&mut self) {
        let opts = self.plan.options();
        self.ola_signal.fill(0.0);
        self.ola_weight.fill(0.0);
        self.trim_remaining = if opts.center { opts.window_len / 2 } else { 0 };
        self.frames_pushed = 0;
    }

    /// Feed one frequency frame (length [`StftPlan::freq_bins`]) reusing caller-owned `workspace`
    /// with zero per-frame FFT scratch allocations, appending newly finalized samples to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `frame.len() != self.plan().freq_bins()`, or
    /// [`SpectralError::Fft`] if the underlying inverse FFT fails.
    pub fn push_frame_with_workspace(
        &mut self,
        frame: &[Complex<F>],
        out: &mut Vec<F>,
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let expected = self.plan.freq_bins();
        if frame.len() != expected {
            return Err(SpectralError::LengthMismatch {
                expected,
                actual: frame.len(),
            });
        }

        let opts = self.plan.options();
        let win_len = opts.window_len;
        let hop = opts.hop_len;
        let w = self.plan.window().as_slice();

        self.plan
            .rfft()
            .inverse_normalized_with(frame, &mut self.time_buf, workspace)?;

        for i in 0..win_len {
            let wi = w[i].to_f64();
            let yi = self.time_buf[i].to_f64();
            self.ola_signal[i] += yi * wi;
            self.ola_weight[i] += wi * wi;
        }

        for i in 0..hop {
            if self.trim_remaining > 0 {
                self.trim_remaining -= 1;
            } else {
                let wt = self.ola_weight[i];
                let sample = if wt > 1e-18 {
                    self.ola_signal[i] / wt
                } else {
                    0.0
                };
                out.push(F::from_f64(sample));
            }
        }

        let keep = win_len - hop;
        self.ola_signal.copy_within(hop..win_len, 0);
        self.ola_weight.copy_within(hop..win_len, 0);
        self.ola_signal[keep..].fill(0.0);
        self.ola_weight[keep..].fill(0.0);

        self.frames_pushed += 1;
        Ok(())
    }

    /// Feed one frequency frame (length [`StftPlan::freq_bins`]) and append newly finalized
    /// time-domain samples to `out`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `frame.len() != self.plan().freq_bins()`, or
    /// [`SpectralError::Fft`] if the underlying inverse FFT fails.
    pub fn push_frame(
        &mut self,
        frame: &[Complex<F>],
        out: &mut Vec<F>,
    ) -> Result<(), SpectralError> {
        let mut ws = core::mem::take(&mut self.ws.0);
        let res = self.push_frame_with_workspace(frame, out, &mut ws);
        self.ws.0 = ws;
        res
    }

    /// Flush the remaining overlap-add tail into `out` (trimming trailing center padding when
    /// `opts.center == true`) and reset internal state.
    pub fn flush(&mut self, out: &mut Vec<F>) {
        let opts = self.plan.options();
        let win_len = opts.window_len;
        let hop = opts.hop_len;
        let keep = win_len - hop;

        for i in 0..keep {
            if self.trim_remaining > 0 {
                self.trim_remaining -= 1;
            } else {
                let wt = self.ola_weight[i];
                let sample = if wt > 1e-18 {
                    self.ola_signal[i] / wt
                } else {
                    0.0
                };
                out.push(F::from_f64(sample));
            }
        }

        if opts.center {
            let trail_pad = win_len / 2;
            let new_len = out.len().saturating_sub(trail_pad);
            out.truncate(new_len);
        }

        self.reset();
    }
}

// ============================================================================
// Uniformly Partitioned Overlap-Save (UPOLS) Real-Time Convolver
// ============================================================================

/// Real-time Uniformly Partitioned Overlap-Save (`UPOLS`) streaming FIR convolver.
///
/// Splits an arbitrarily long impulse response `kernel` of length `L` into
/// `P = ceil(L / block_size)` frequency-domain partitions and convolves incoming audio or
/// waveform blocks with fixed `block_size`-sample algorithmic latency and zero per-block
/// heap allocations in [`Self::process_block`].
///
/// ```rust
/// use furrier_spectral::PartitionedConvolver;
///
/// let kernel = vec![0.25_f64, 0.5, 0.25, -0.1, 0.05];
/// let mut conv = PartitionedConvolver::new(&kernel, 4).unwrap();
/// let mut out = vec![0.0_f64; 4];
/// conv.process_block(&[1.0, 0.0, 0.0, 0.0], &mut out).unwrap();
/// assert!((out[0] - 0.25).abs() < 1e-12);
/// assert!((out[1] - 0.5).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct PartitionedConvolver<F: Float> {
    block_size: usize,
    fft_len: usize,
    spec_len: usize,
    kernel_len: usize,
    num_partitions: usize,
    rfft: RfftPlan<F>,
    /// Precomputed, `1 / fft_len`-scaled partition spectra (`num_partitions * spec_len`).
    kernel_fdl: Vec<Complex<F>>,
    /// Circular frequency-domain delay line of past input spectra (`num_partitions * spec_len`).
    input_fdl: Vec<Complex<F>>,
    fdl_head: usize,
    /// Overlap-save input window (`[prev_block (B), curr_block (B), zero_pad]`, length `fft_len`).
    time_in: Vec<F>,
    /// Accumulator spectrum (length `spec_len`).
    acc_spec: Vec<Complex<F>>,
    /// Inverse FFT time-domain output scratch (length `fft_len`).
    time_out: Vec<F>,
    /// Buffered partial input samples for [`Self::process_slice`].
    partial_in: Vec<F>,
    /// Pre-allocated internal scratch workspace for zero-alloc [`Self::process_block`].
    ws: InternalWorkspace,
}

impl<F: Float> PartitionedConvolver<F> {
    /// Construct a UPOLS partitioned convolver for impulse response `kernel` and fixed
    /// processing block size `block_size >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `kernel.is_empty()` or `block_size == 0`.
    pub fn new(kernel: &[F], block_size: usize) -> Result<Self, SpectralError> {
        if kernel.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "PartitionedConvolver requires a non-empty kernel".into(),
            });
        }

        if block_size == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "PartitionedConvolver block_size must be at least 1".into(),
            });
        }

        let min_fft = block_size
            .checked_mul(2)
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "PartitionedConvolver block_size overflow".into(),
            })?;
        let fft_len = next_fast_len(min_fft);
        let rfft = RfftPlan::<F>::new(fft_len)?;
        let spec_len = rfft.spectrum_len();
        let num_partitions = kernel.len().div_ceil(block_size);

        let mut kernel_fdl = vec![Complex::new(F::ZERO, F::ZERO); num_partitions * spec_len];
        let mut part_time = vec![F::ZERO; fft_len];
        let mut ws = FftWorkspace::with_req(rfft.forward_scratch_req());
        let inv_n = F::from_f64(1.0 / (fft_len as f64));

        for p in 0..num_partitions {
            let start = p * block_size;
            let end = (start + block_size).min(kernel.len());
            let len = end - start;

            part_time.fill(F::ZERO);
            part_time[..len].copy_from_slice(&kernel[start..end]);

            let dst = &mut kernel_fdl[p * spec_len..(p + 1) * spec_len];
            rfft.forward_with(&part_time, dst, &mut ws)?;

            for slot in dst.iter_mut() {
                *slot = Complex::new(slot.re * inv_n, slot.im * inv_n);
            }
        }

        let scratch_req = rfft.forward_scratch_req().or(rfft.inverse_scratch_req());
        ws.ensure(scratch_req);

        Ok(Self {
            block_size,
            fft_len,
            spec_len,
            kernel_len: kernel.len(),
            num_partitions,
            rfft,
            kernel_fdl,
            input_fdl: vec![Complex::new(F::ZERO, F::ZERO); num_partitions * spec_len],
            fdl_head: 0,
            time_in: vec![F::ZERO; fft_len],
            acc_spec: vec![Complex::new(F::ZERO, F::ZERO); spec_len],
            time_out: vec![F::ZERO; fft_len],
            partial_in: Vec::with_capacity(block_size),
            ws: InternalWorkspace(ws),
        })
    }

    /// Processing block size `B` (samples per [`Self::process_block`] call).
    #[must_use]
    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Number of uniform frequency-domain partitions `ceil(kernel_len / block_size)`.
    #[must_use]
    #[inline]
    pub fn num_partitions(&self) -> usize {
        self.num_partitions
    }

    /// Original impulse response length in samples.
    #[must_use]
    #[inline]
    pub fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Scratch requirement for [`Self::process_block_with`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        self.rfft
            .forward_scratch_req()
            .or(self.rfft.inverse_scratch_req())
    }

    /// Clear delay-line history and partial input buffers for reuse on a new signal.
    pub fn reset(&mut self) {
        self.input_fdl.fill(Complex::new(F::ZERO, F::ZERO));
        self.fdl_head = 0;
        self.time_in.fill(F::ZERO);
        self.acc_spec.fill(Complex::new(F::ZERO, F::ZERO));
        self.time_out.fill(F::ZERO);
        self.partial_in.clear();
    }

    /// Process exactly one block of length `self.block_size()` with zero heap allocations
    /// using caller-provided [`MemStack`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.block_size()` or
    /// `output.len() != self.block_size()`, or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::scratch_req`] (`FftError::ScratchTooSmall`) or an underlying FFT fails.
    pub fn process_block_with_stack(
        &mut self,
        input: &[F],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let b = self.block_size;
        if input.len() != b {
            return Err(SpectralError::LengthMismatch {
                expected: b,
                actual: input.len(),
            });
        }

        if output.len() != b {
            return Err(SpectralError::LengthMismatch {
                expected: b,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        // Shift previous block into `time_in[0..b]` and copy new block into `time_in[b..2*b]`.
        self.time_in.copy_within(b..2 * b, 0);
        self.time_in[b..2 * b].copy_from_slice(input);
        self.time_in[2 * b..self.fft_len].fill(F::ZERO);

        // Advance circular FDL head backward by 1 so slot `fdl_head` holds the newest input block.
        self.fdl_head = if self.fdl_head == 0 {
            self.num_partitions - 1
        } else {
            self.fdl_head - 1
        };

        let head_off = self.fdl_head * self.spec_len;
        self.rfft.forward_with_stack(
            &self.time_in,
            &mut self.input_fdl[head_off..head_off + self.spec_len],
            stack,
        )?;

        self.acc_spec.fill(Complex::new(F::ZERO, F::ZERO));

        for p in 0..self.num_partitions {
            let fdl_slot = (self.fdl_head + p) % self.num_partitions;
            let x_spec = &self.input_fdl[fdl_slot * self.spec_len..(fdl_slot + 1) * self.spec_len];
            let h_spec = &self.kernel_fdl[p * self.spec_len..(p + 1) * self.spec_len];

            for ((acc, &x), &h) in self
                .acc_spec
                .iter_mut()
                .zip(x_spec.iter())
                .zip(h_spec.iter())
            {
                *acc += x * h;
            }
        }

        self.rfft
            .inverse_with_stack(&self.acc_spec, &mut self.time_out, stack)?;

        output.copy_from_slice(&self.time_out[b..2 * b]);
        Ok(())
    }

    /// Process exactly one block of length `self.block_size()` with zero warm heap allocations
    /// using caller-provided [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.block_size()` or
    /// `output.len() != self.block_size()`, or [`SpectralError::Fft`] if an underlying FFT fails.
    #[inline]
    pub fn process_block_with(
        &mut self,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.process_block_with_stack(input, output, stack)
    }

    /// Process exactly one block of length `self.block_size()` with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.block_size()` or
    /// `output.len() != self.block_size()`, or [`SpectralError::Fft`] if an underlying FFT fails.
    pub fn process_block(&mut self, input: &[F], output: &mut [F]) -> Result<(), SpectralError> {
        let mut ws = core::mem::take(&mut self.ws.0);
        let res = self.process_block_with(input, output, &mut ws);
        self.ws.0 = ws;
        res
    }

    /// Process an arbitrarily sized input chunk, emitting every newly completed block of
    /// convolved output samples (buffering any remainder `< block_size` for the next call).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying block FFT fails.
    pub fn process_slice(&mut self, input: &[F]) -> Result<Vec<F>, SpectralError> {
        let b = self.block_size;
        let mut out = Vec::new();
        let mut block_out = vec![F::ZERO; b];
        let mut ws = core::mem::take(&mut self.ws.0);
        let mut pos = 0usize;

        let res = (|| -> Result<(), SpectralError> {
            if !self.partial_in.is_empty() {
                let need = b - self.partial_in.len();
                let take = need.min(input.len());
                self.partial_in.extend_from_slice(&input[..take]);
                pos += take;

                if self.partial_in.len() == b {
                    let mut block = core::mem::take(&mut self.partial_in);
                    let r = self.process_block_with(&block, &mut block_out, &mut ws);
                    block.clear();
                    self.partial_in = block;
                    r?;
                    out.extend_from_slice(&block_out);
                }
            }

            while pos + b <= input.len() {
                self.process_block_with(&input[pos..pos + b], &mut block_out, &mut ws)?;
                out.extend_from_slice(&block_out);
                pos += b;
            }

            if pos < input.len() {
                self.partial_in.extend_from_slice(&input[pos..]);
            }

            Ok(())
        })();

        self.ws.0 = ws;
        res?;
        Ok(out)
    }

    /// Flush any buffered partial input plus the remaining `kernel_len - 1` impulse-response
    /// tail samples, then reset the convolver state.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if an underlying block FFT fails.
    pub fn flush(&mut self) -> Result<Vec<F>, SpectralError> {
        let b = self.block_size;
        let buffered = self.partial_in.len();
        let tail_needed = buffered + self.kernel_len.saturating_sub(1);

        if tail_needed == 0 {
            self.reset();
            return Ok(Vec::new());
        }

        let mut out = Vec::with_capacity(tail_needed);
        let mut block_in = vec![F::ZERO; b];
        let mut block_out = vec![F::ZERO; b];
        let mut ws = core::mem::take(&mut self.ws.0);

        let res = (|| -> Result<(), SpectralError> {
            if buffered > 0 {
                block_in[..buffered].copy_from_slice(&self.partial_in);
                self.partial_in.clear();
                self.process_block_with(&block_in, &mut block_out, &mut ws)?;
                out.extend_from_slice(&block_out);
                block_in.fill(F::ZERO);
            }

            while out.len() < tail_needed {
                self.process_block_with(&block_in, &mut block_out, &mut ws)?;
                out.extend_from_slice(&block_out);
            }

            Ok(())
        })();

        self.ws.0 = ws;
        res?;
        out.truncate(tail_needed);
        self.reset();
        Ok(out)
    }
}
