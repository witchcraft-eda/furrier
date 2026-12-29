use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::{Complex, FftError, FftPlan, StackReq};
use crate::spectral::{ChannelizerConfig, SpectralError, design_channelizer_prototype};

#[cfg(feature = "metal")]
use crate::metal::MetalChannelizer;

#[cfg(feature = "hip")]
use crate::hip::HipChannelizer;

use super::workspace::host_validate_bytes;
use super::{
    AutoBackend, AutoDeviceBuffer, AutoError, AutoPolicy, AutoScalar, AutoWorkspace, SpectralEngine,
};

// ============================================================================
// AutoChannelizer<F>: Backend-neutral Polyphase Filterbank Channelizer (DDC / DUC)
// ============================================================================

struct CpuChannelizer<F: AutoScalar> {
    num_channels: usize,
    taps_per_channel: usize,
    analysis_branches: Vec<F>,
    synthesis_branches: Vec<F>,
    fft: FftPlan<F>,
}

impl<F: AutoScalar> CpuChannelizer<F> {
    fn from_prototype(num_channels: usize, prototype: &[F]) -> Result<Self, AutoError> {
        if num_channels < 2 {
            return Err(SpectralError::InvalidParameter {
                message: std::format!("num_channels must be >= 2, got {num_channels}"),
            }
            .into());
        }

        if prototype.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be non-empty".into(),
            }
            .into());
        }

        if prototype.iter().any(|h| !h.to_f64().is_finite()) {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be finite".into(),
            }
            .into());
        }

        let p = prototype.len().div_ceil(num_channels);
        let gain = num_channels as f64;
        let mut analysis_branches = vec![F::ZERO; num_channels * p];
        let mut synthesis_branches = vec![F::ZERO; num_channels * p];

        for m in 0..num_channels {
            for tap in 0..p {
                let src = m + tap * num_channels;
                if src < prototype.len() {
                    let h = prototype[src];
                    analysis_branches[m * p + tap] = h;
                    synthesis_branches[m * p + tap] = F::from_f64(h.to_f64() * gain);
                }
            }
        }

        let fft = FftPlan::<F>::new(num_channels)?;

        Ok(Self {
            num_channels,
            taps_per_channel: p,
            analysis_branches,
            synthesis_branches,
            fft,
        })
    }

    fn analyze_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        channel_major: bool,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let m_tot = self.num_channels;
        let p = self.taps_per_channel;
        let num_frames = input.len() / m_tot;
        let req = StackReq::new::<Complex<F>>(m_tot).and(self.fft.scratch_req());
        let stack = ws.cpu_mut().stack_for(req);
        let (mut frame_buf, sub_stack) =
            stack.make_aligned_with(m_tot, align_of::<Complex<F>>(), |_| {
                Complex::new(F::ZERO, F::ZERO)
            });

        for f in 0..num_frames {
            let max_tap = (f + 1).min(p);

            for m in 0..m_tot {
                let rev_m = m_tot - 1 - m;
                let b_base = m * p;
                let mut acc_re = 0.0_f64;
                let mut acc_im = 0.0_f64;

                for tap in 0..max_tap {
                    let s = input[(f - tap) * m_tot + rev_m];
                    let h = self.analysis_branches[b_base + tap].to_f64();
                    acc_re += s.re.to_f64() * h;
                    acc_im += s.im.to_f64() * h;
                }

                frame_buf[m] = Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
            }

            self.fft.inverse_with_stack(&mut frame_buf, sub_stack)?;

            if channel_major {
                for ch in 0..m_tot {
                    output[ch * num_frames + f] = frame_buf[ch];
                }
            } else {
                output[f * m_tot..(f + 1) * m_tot].copy_from_slice(&frame_buf);
            }
        }

        Ok(())
    }

    fn analyze_real_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let m_tot = self.num_channels;
        let p = self.taps_per_channel;
        let num_frames = input.len() / m_tot;
        let req = self.fft.scratch_req();
        let stack = ws.cpu_mut().stack_for(req);

        for f in 0..num_frames {
            let max_tap = (f + 1).min(p);
            let out_frame = &mut output[f * m_tot..(f + 1) * m_tot];

            for (m, slot) in out_frame.iter_mut().enumerate().take(m_tot) {
                let rev_m = m_tot - 1 - m;
                let b_base = m * p;
                let mut acc = 0.0_f64;

                for tap in 0..max_tap {
                    let s = input[(f - tap) * m_tot + rev_m].to_f64();
                    let h = self.analysis_branches[b_base + tap].to_f64();
                    acc += s * h;
                }

                *slot = Complex::new(F::from_f64(acc), F::ZERO);
            }

            self.fft.inverse_with_stack(out_frame, stack)?;
        }

        Ok(())
    }

    fn synthesize_with(
        &self,
        channels_in: &[Complex<F>],
        wideband_out: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        let m_tot = self.num_channels;
        let p = self.taps_per_channel;
        let total = channels_in.len();
        let num_frames = total / m_tot;
        let req = StackReq::new::<Complex<F>>(total).and(self.fft.scratch_req());
        let stack = ws.cpu_mut().stack_for(req);
        let (mut ifft_buf, sub_stack) =
            stack.make_aligned_with(total, align_of::<Complex<F>>(), |i| channels_in[i]);

        for f in 0..num_frames {
            self.fft
                .inverse_with_stack(&mut ifft_buf[f * m_tot..(f + 1) * m_tot], sub_stack)?;
        }

        for f in 0..num_frames {
            let max_tap = (f + 1).min(p);

            for m in 0..m_tot {
                let b_base = m * p;
                let mut acc_re = 0.0_f64;
                let mut acc_im = 0.0_f64;

                for tap in 0..max_tap {
                    let s = ifft_buf[(f - tap) * m_tot + m];
                    let h = self.synthesis_branches[b_base + tap].to_f64();
                    acc_re += s.re.to_f64() * h;
                    acc_im += s.im.to_f64() * h;
                }

                wideband_out[f * m_tot + m] =
                    Complex::new(F::from_f64(acc_re), F::from_f64(acc_im));
            }
        }

        Ok(())
    }
}

enum AutoChannelizerInner<F: AutoScalar> {
    Cpu(CpuChannelizer<F>),
    #[cfg(feature = "metal")]
    Metal(MetalChannelizer<F>),
    #[cfg(feature = "hip")]
    Hip(HipChannelizer<F>),
}

/// Unified backend-neutral $M$-channel DFT-modulated Polyphase Analysis/Synthesis Channelizer
/// (`DDC` & `DUC`) routing seamlessly across Apple Metal ([`crate::metal::MetalChannelizer`]),
/// AMD HIP ([`crate::hip::HipChannelizer`]), and CPU.
pub struct AutoChannelizer<F: AutoScalar> {
    num_channels: usize,
    taps_per_channel: usize,
    backend: AutoBackend,
    inner: AutoChannelizerInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoChannelizer<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoChannelizer")
            .field("num_channels", &self.num_channels)
            .field("taps_per_channel", &self.taps_per_channel)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoChannelizer<F> {
    /// Construct an $M$-channel backend-neutral polyphase channelizer from `config` using
    /// `engine` (`frames_hint = 64`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `config` is invalid or backend setup fails.
    pub fn new(config: ChannelizerConfig, engine: &SpectralEngine) -> Result<Self, AutoError> {
        Self::with_frames_hint(config, 64, engine)
    }

    /// Construct an $M$-channel backend-neutral polyphase channelizer sized for `frames_hint`
    /// frames per block.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_frames_hint(
        config: ChannelizerConfig,
        frames_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let prototype = design_channelizer_prototype::<F>(&config)?;
        Self::with_prototype(config.num_channels, &prototype, frames_hint, engine)
    }

    /// Construct an $M$-channel backend-neutral polyphase channelizer from custom prototype taps.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `num_channels < 2`, `prototype` is empty or non-finite, or
    /// backend setup fails.
    pub fn with_prototype(
        num_channels: usize,
        prototype: &[F],
        frames_hint: usize,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        if num_channels < 2 {
            return Err(SpectralError::InvalidParameter {
                message: std::format!("num_channels must be >= 2, got {num_channels}"),
            }
            .into());
        }

        if prototype.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "channelizer prototype filter must be non-empty".into(),
            }
            .into());
        }

        let taps_per_channel = prototype.len().div_ceil(num_channels);
        let work = num_channels
            .saturating_mul(taps_per_channel)
            .saturating_mul(frames_hint.max(1));
        let mut backend = engine.select_backend_for::<F>(work)?;

        if backend == AutoBackend::Parallel {
            if engine.policy() == AutoPolicy::ForceParallel {
                return Err(AutoError::UnsupportedBackend {
                    message: "AutoChannelizer does not yet implement the Parallel backend".into(),
                });
            }
            backend = AutoBackend::Cpu;
        }

        let inner = match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => AutoChannelizerInner::Cpu(
                CpuChannelizer::<F>::from_prototype(num_channels, prototype)?,
            ),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => AutoChannelizerInner::Metal(
                MetalChannelizer::<F>::with_prototype(num_channels, prototype)?,
            ),
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => AutoChannelizerInner::Hip(HipChannelizer::<F>::with_prototype(
                num_channels,
                prototype,
            )?),
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            num_channels,
            taps_per_channel,
            backend,
            inner,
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

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Analyze a wideband complex signal (`input.len() % num_channels() == 0`) into frame-major
    /// subband frames `[num_frames][num_channels]` reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend execution failure.
    pub fn analyze_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        self.analyze_host_impl(input, output, false, ws)
    }

    /// Analyze a wideband complex signal into channel-major subbands `[num_channels][num_frames]`
    /// reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze_channel_major_with(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        self.analyze_host_impl(input, output, true, ws)
    }

    fn analyze_host_impl(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        channel_major: bool,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !input.len().is_multiple_of(self.num_channels) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_channels,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }

        if input.is_empty() {
            return Ok(());
        }

        match &self.inner {
            AutoChannelizerInner::Cpu(c) => {
                c.analyze_with(input, output, channel_major, ws)?;
            }
            #[cfg(feature = "metal")]
            AutoChannelizerInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                if channel_major {
                    p.analyze_channel_major_with(input, output, mws)?;
                } else {
                    p.analyze_with(input, output, mws)?;
                }
            }
            #[cfg(feature = "hip")]
            AutoChannelizerInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                if channel_major {
                    p.analyze_channel_major_with(input, output, hws)?;
                } else {
                    p.analyze_with(input, output, hws)?;
                }
            }
        }

        Ok(())
    }

    /// Analyze a wideband real signal (`input.len() % num_channels() == 0`) into frame-major
    /// complex subband frames reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze_real_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !input.len().is_multiple_of(self.num_channels) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_channels,
                actual: input.len(),
            }
            .into());
        }

        if output.len() != input.len() {
            return Err(FftError::LengthMismatch {
                expected: input.len(),
                actual: output.len(),
            }
            .into());
        }

        if input.is_empty() {
            return Ok(());
        }

        match &self.inner {
            AutoChannelizerInner::Cpu(c) => {
                c.analyze_real_with(input, output, ws)?;
            }
            #[cfg(feature = "metal")]
            AutoChannelizerInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.analyze_real_with(input, output, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoChannelizerInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.analyze_real_with(input, output, hws)?;
            }
        }

        Ok(())
    }

    /// Synthesize frame-major subband frames back into a wideband complex stream (DUC) reusing
    /// pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn synthesize_with(
        &self,
        channels_in: &[Complex<F>],
        wideband_out: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if !channels_in.len().is_multiple_of(self.num_channels) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_channels,
                actual: channels_in.len(),
            }
            .into());
        }

        if wideband_out.len() != channels_in.len() {
            return Err(FftError::LengthMismatch {
                expected: channels_in.len(),
                actual: wideband_out.len(),
            }
            .into());
        }

        if channels_in.is_empty() {
            return Ok(());
        }

        match &self.inner {
            AutoChannelizerInner::Cpu(c) => {
                c.synthesize_with(channels_in, wideband_out, ws)?;
            }
            #[cfg(feature = "metal")]
            AutoChannelizerInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.synthesize_with(channels_in, wideband_out, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoChannelizerInner::Hip(p) => {
                let hws = ws.hip_mut(p.context())?;
                p.synthesize_with(channels_in, wideband_out, hws)?;
            }
        }

        Ok(())
    }

    /// Convenience allocating frame-major complex DDC analysis.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_with`].
    pub fn analyze(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        let mut ws = AutoWorkspace::new();
        self.analyze_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating frame-major real DDC analysis.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_real_with`].
    pub fn analyze_real(&self, input: &[F]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); input.len()];
        let mut ws = AutoWorkspace::new();
        self.analyze_real_with(input, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating frame-major DUC synthesis.
    ///
    /// # Errors
    ///
    /// See [`Self::synthesize_with`].
    pub fn synthesize(&self, channels_in: &[Complex<F>]) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); channels_in.len()];
        let mut ws = AutoWorkspace::new();
        self.synthesize_with(channels_in, &mut out, &mut ws)?;

        Ok(out)
    }

    /// Execute complex DDC analysis directly between resident [`AutoDeviceBuffer`]s with zero
    /// host copies on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or the
    /// underlying backend error.
    pub fn analyze_device_with(
        &self,
        input: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        num_frames: usize,
        channel_major: bool,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        if num_frames == 0 {
            return Ok(());
        }

        let total = num_frames
            .checked_mul(self.num_channels)
            .ok_or(FftError::SizeOverflow)?;

        match (&self.inner, input, output) {
            (
                AutoChannelizerInner::Cpu(_),
                AutoDeviceBuffer::Host(ib),
                AutoDeviceBuffer::Host(ob),
            ) => {
                let need = host_validate_bytes(ib, total, size_of::<Complex<F>>())?;
                let out_need = host_validate_bytes(ob, total, size_of::<Complex<F>>())?;
                let mut host_in = vec![Complex::new(F::ZERO, F::ZERO); total];
                let mut host_out = vec![Complex::new(F::ZERO, F::ZERO); total];
                F::read_complex_le(&ib[..need], &mut host_in);
                self.analyze_host_impl(&host_in, &mut host_out, channel_major, ws)?;
                F::write_complex_le(&host_out, &mut ob[..out_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoChannelizerInner::Metal(p),
                AutoDeviceBuffer::Metal(ib),
                AutoDeviceBuffer::Metal(ob),
            ) => {
                let mws = ws.metal_mut(p.context());
                p.analyze_shared_with(ib, ob, num_frames, channel_major, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (
                AutoChannelizerInner::Hip(p),
                AutoDeviceBuffer::Hip(ib),
                AutoDeviceBuffer::Hip(ob),
            ) => {
                let sb = if channel_major {
                    p.analyze_channel_major_scratch_bytes(num_frames)
                } else {
                    p.analyze_scratch_bytes(num_frames)
                };
                let hws = ws.hip_mut(p.context())?;
                let (flight, scratch) = hws.flight_and_opt_scratch(sb)?;
                p.analyze_device(ib, ob, scratch, num_frames, channel_major, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoChannelizer::analyze_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute complex DDC analysis directly between resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::analyze_device_with`].
    pub fn analyze_device(
        &self,
        input: &AutoDeviceBuffer,
        output: &mut AutoDeviceBuffer,
        num_frames: usize,
        channel_major: bool,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.analyze_device_with(input, output, num_frames, channel_major, &mut ws)
    }
}
