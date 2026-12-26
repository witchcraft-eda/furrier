//! Out-of-core bounded-RAM streaming spectral engine ([`OutOfCoreSpectralReader`]) driving
//! [`StreamingWelch`], [`StreamingStft`], [`PartitionedConvolver`], and [`SerdesEyeAccumulator`]
//! across arbitrarily long (`100M+`-sample / multi-GB) traces in strictly `O(nfft + chunk_len)`
//! working memory (`no_std + alloc`, `#![forbid(unsafe_code)]`; optional `std::io::Read` binary
//! stream sources under `feature = "std"`).

#[cfg(feature = "std")]
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use furrier_core::FftWorkspace;

use crate::SpectralError;
use crate::psd::{PsdReport, WelchOptions};
use crate::serdes::{SerdesEyeAccumulator, SerdesEyeOptions, SerdesEyeReport};
use crate::stft::StftOptions;
use crate::streaming::{PartitionedConvolver, StreamingStft, StreamingWelch};

/// Pull-based sample-chunk producer for bounded-RAM out-of-core spectral analysis.
///
/// Implementors write up to `buf.len()` consecutive samples into `buf` and return the number of
/// samples written. Returning `Ok(0)` signals end-of-stream (`EOF`).
pub trait SampleChunkSource<F: Float> {
    /// Read the next contiguous chunk of samples into `buf`, returning `0` at end-of-stream.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if an underlying I/O or format read error occurs.
    fn next_chunk(&mut self, buf: &mut [F]) -> Result<usize, SpectralError>;
}

/// Chunked [`SampleChunkSource`] adapter over an in-memory slice `&[F]`.
#[derive(Clone, Copy, Debug)]
pub struct SliceChunkSource<'a, F> {
    slice: &'a [F],
    pos: usize,
}

impl<'a, F> SliceChunkSource<'a, F> {
    /// Wrap `slice` as a pull-based chunk source.
    #[must_use]
    pub const fn new(slice: &'a [F]) -> Self {
        Self { slice, pos: 0 }
    }

    /// Number of samples remaining unread.
    #[must_use]
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.slice.len().saturating_sub(self.pos)
    }
}

impl<F: Float> SampleChunkSource<F> for SliceChunkSource<'_, F> {
    fn next_chunk(&mut self, buf: &mut [F]) -> Result<usize, SpectralError> {
        let avail = self.slice.len().saturating_sub(self.pos);
        let take = avail.min(buf.len());
        if take == 0 {
            return Ok(0);
        }

        buf[..take].copy_from_slice(&self.slice[self.pos..self.pos + take]);
        self.pos += take;

        Ok(take)
    }
}

/// Procedural zero-storage [`SampleChunkSource`] generating `total_samples` samples on the fly
/// via a closure `FnMut(u64) -> F` (`O(1)` memory even for `100M+`-sample streams).
#[derive(Clone, Debug)]
pub struct GeneratorChunkSource<F, G> {
    total_samples: u64,
    pos: u64,
    generator: G,
    _marker: core::marker::PhantomData<F>,
}

impl<F: Float, G: FnMut(u64) -> F> GeneratorChunkSource<F, G> {
    /// Create a generator chunk source yielding `total_samples` samples from `generator(index)`.
    #[must_use]
    pub const fn new(total_samples: u64, generator: G) -> Self {
        Self {
            total_samples,
            pos: 0,
            generator,
            _marker: core::marker::PhantomData,
        }
    }

    /// Number of samples emitted so far.
    #[must_use]
    #[inline]
    pub const fn position(&self) -> u64 {
        self.pos
    }
}

impl<F: Float, G: FnMut(u64) -> F> SampleChunkSource<F> for GeneratorChunkSource<F, G> {
    fn next_chunk(&mut self, buf: &mut [F]) -> Result<usize, SpectralError> {
        let rem = self.total_samples.saturating_sub(self.pos);
        let take = (rem.min(buf.len() as u64)) as usize;
        if take == 0 {
            return Ok(0);
        }

        for slot in &mut buf[..take] {
            *slot = (self.generator)(self.pos);
            self.pos += 1;
        }

        Ok(take)
    }
}

/// Streaming little-endian binary `f64` reader implementing [`SampleChunkSource<f64>`] over any
/// [`std::io::Read`] (such as a buffered file or SPICE `.raw` binary channel) in strictly
/// `O(chunk_len)` RAM.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct LeF64ReaderSource<R: std::io::Read> {
    reader: R,
    byte_buf: Vec<u8>,
}

#[cfg(feature = "std")]
impl<R: std::io::Read> LeF64ReaderSource<R> {
    /// Wrap `reader` with a fixed-size byte staging buffer capable of reading `max_samples_per_read`
    /// `f64` values per I/O call.
    #[must_use]
    pub fn new(reader: R, max_samples_per_read: usize) -> Self {
        let cap = max_samples_per_read.max(256) * size_of::<f64>();
        Self {
            reader,
            byte_buf: vec![0u8; cap],
        }
    }

    /// Consume the adapter and recover the underlying reader.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

#[cfg(feature = "std")]
impl<R: std::io::Read> SampleChunkSource<f64> for LeF64ReaderSource<R> {
    fn next_chunk(&mut self, buf: &mut [f64]) -> Result<usize, SpectralError> {
        if buf.is_empty() {
            return Ok(0);
        }

        let max_samps = buf.len().min(self.byte_buf.len() / size_of::<f64>());
        let want_bytes = max_samps * size_of::<f64>();
        let mut filled = 0usize;

        while filled < want_bytes {
            match self.reader.read(&mut self.byte_buf[filled..want_bytes]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(SpectralError::InvalidParameter {
                        message: format!("out-of-core f64 stream I/O error: {e}"),
                    });
                }
            }
        }

        let count = filled / size_of::<f64>();
        if !filled.is_multiple_of(size_of::<f64>()) {
            return Err(SpectralError::InvalidParameter {
                message: "out-of-core f64 stream ended on a partial 8-byte sample".into(),
            });
        }

        for (chunk, dst) in self.byte_buf[..count * 8]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(buf[..count].iter_mut())
        {
            *dst = f64::from_le_bytes(*chunk);
        }

        Ok(count)
    }
}

/// Streaming little-endian binary `f32` reader implementing [`SampleChunkSource<f32>`] over any
/// [`std::io::Read`] in strictly `O(chunk_len)` RAM.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct LeF32ReaderSource<R: std::io::Read> {
    reader: R,
    byte_buf: Vec<u8>,
}

#[cfg(feature = "std")]
impl<R: std::io::Read> LeF32ReaderSource<R> {
    /// Wrap `reader` with a fixed-size byte staging buffer capable of reading `max_samples_per_read`
    /// `f32` values per I/O call.
    #[must_use]
    pub fn new(reader: R, max_samples_per_read: usize) -> Self {
        let cap = max_samples_per_read.max(256) * size_of::<f32>();
        Self {
            reader,
            byte_buf: vec![0u8; cap],
        }
    }

    /// Consume the adapter and recover the underlying reader.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

#[cfg(feature = "std")]
impl<R: std::io::Read> SampleChunkSource<f32> for LeF32ReaderSource<R> {
    fn next_chunk(&mut self, buf: &mut [f32]) -> Result<usize, SpectralError> {
        if buf.is_empty() {
            return Ok(0);
        }

        let max_samps = buf.len().min(self.byte_buf.len() / size_of::<f32>());
        let want_bytes = max_samps * size_of::<f32>();
        let mut filled = 0usize;

        while filled < want_bytes {
            match self.reader.read(&mut self.byte_buf[filled..want_bytes]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(SpectralError::InvalidParameter {
                        message: format!("out-of-core f32 stream I/O error: {e}"),
                    });
                }
            }
        }

        let count = filled / size_of::<f32>();
        if !filled.is_multiple_of(size_of::<f32>()) {
            return Err(SpectralError::InvalidParameter {
                message: "out-of-core f32 stream ended on a partial 4-byte sample".into(),
            });
        }

        for (chunk, dst) in self.byte_buf[..count * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(buf[..count].iter_mut())
        {
            *dst = f32::from_le_bytes(*chunk);
        }

        Ok(count)
    }
}

/// Summary metadata returned by [`OutOfCoreSpectralReader::stft`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OutOfCoreStftSummary {
    /// Total waveform samples streamed from the source.
    pub total_samples: u64,

    /// Total STFT frames emitted to the consumer callback.
    pub num_frames: usize,

    /// Number of complex frequency bins per emitted frame (`nfft / 2 + 1`).
    pub freq_bins: usize,
}

/// Bounded-RAM out-of-core streaming spectral driver processing arbitrarily long (`100M+`-sample)
/// waveforms in fixed `chunk_len` blocks using a reusable [`FftWorkspace`].
///
/// Memory usage stays strictly `O(chunk_len + nfft)` — typically `< 2 MB` even for multi-gigabyte
/// SPICE `.raw` captures — while matching offline block [`crate::welch`], [`crate::StftPlan`],
/// [`crate::convolve_fft`], and [`crate::analyze_serdes_eye`] within `< 1e-13`.
#[derive(Debug)]
pub struct OutOfCoreSpectralReader<F: Float> {
    chunk_buf: Vec<F>,
    workspace: FftWorkspace,
}

impl<F: Float> OutOfCoreSpectralReader<F> {
    /// Create an out-of-core spectral reader staging `chunk_len` samples per I/O pull
    /// (recommended `16_384..=131_072`, e.g., `65_536` = `512 KiB` for `f64`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `chunk_len == 0`.
    pub fn new(chunk_len: usize) -> Result<Self, SpectralError> {
        if chunk_len == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "OutOfCoreSpectralReader requires chunk_len >= 1".into(),
            });
        }

        Ok(Self {
            chunk_buf: vec![F::ZERO; chunk_len],
            workspace: FftWorkspace::new(),
        })
    }

    /// Configured staging chunk length in samples.
    #[must_use]
    #[inline]
    pub fn chunk_len(&self) -> usize {
        self.chunk_buf.len()
    }

    /// Current staging buffer + reusable FFT scratch working-set footprint in bytes.
    #[must_use]
    pub fn working_set_bytes(&self) -> usize {
        self.chunk_buf.len() * size_of::<F>() + self.workspace.capacity_bytes()
    }

    /// Compute Welch PSD over an arbitrary-length [`SampleChunkSource`] in strictly `O(chunk_len + nfft)`
    /// RAM, matching monolithic [`crate::welch`] to `< 1e-13`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError`] if `opts` or `sample_rate_hz` is invalid, source reading fails,
    /// or the stream has fewer than `opts.segment_len` samples.
    pub fn welch<S: SampleChunkSource<F>>(
        &mut self,
        source: &mut S,
        sample_rate_hz: F,
        opts: WelchOptions,
    ) -> Result<PsdReport<F>, SpectralError> {
        let mut sw = StreamingWelch::<F>::new(opts)?;

        loop {
            let n_read = source.next_chunk(&mut self.chunk_buf)?;
            if n_read == 0 {
                break;
            }
            sw.push_with_workspace(&self.chunk_buf[..n_read], &mut self.workspace)?;
        }

        sw.finish(sample_rate_hz)
    }

    /// Stream STFT frames over an arbitrary-length [`SampleChunkSource`], invoking
    /// `on_frame(frame_idx, spectrum)` for each frame without ever storing the full spectrogram
    /// in memory.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError`] if `opts` is invalid, source reading fails, or `on_frame` returns
    /// an error.
    pub fn stft<S, G>(
        &mut self,
        source: &mut S,
        opts: StftOptions,
        mut on_frame: G,
    ) -> Result<OutOfCoreStftSummary, SpectralError>
    where
        S: SampleChunkSource<F>,
        G: FnMut(usize, &[Complex<F>]) -> Result<(), SpectralError>,
    {
        let mut stft = StreamingStft::<F>::new(opts)?;
        let freq_bins = stft.plan().freq_bins();
        let mut total_samples = 0u64;
        let mut frame_idx = 0usize;
        let mut callback_err: Option<SpectralError> = None;

        loop {
            let n_read = source.next_chunk(&mut self.chunk_buf)?;
            if n_read == 0 {
                break;
            }

            total_samples += n_read as u64;
            stft.push_with_workspace(&self.chunk_buf[..n_read], &mut self.workspace, |frame| {
                if callback_err.is_none() {
                    if let Err(e) = on_frame(frame_idx, frame) {
                        callback_err = Some(e);
                    } else {
                        frame_idx += 1;
                    }
                }
            })?;

            if let Some(err) = callback_err.take() {
                return Err(err);
            }
        }

        stft.flush_with_workspace(&mut self.workspace, |frame| {
            if callback_err.is_none() {
                if let Err(e) = on_frame(frame_idx, frame) {
                    callback_err = Some(e);
                } else {
                    frame_idx += 1;
                }
            }
        })?;

        if let Some(err) = callback_err {
            return Err(err);
        }

        Ok(OutOfCoreStftSummary {
            total_samples,
            num_frames: frame_idx,
            freq_bins,
        })
    }

    /// Stream uniform-partitioned overlap-save (`UPOLS`) convolution of an arbitrary-length source
    /// against `kernel` with fixed latency `block_size`, emitting output blocks via `on_block`
    /// (including the `kernel.len() - 1` sample tail flush) and returning the total output samples
    /// emitted (`total_input_samples + kernel.len() - 1`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError`] if `kernel` or `block_size` is invalid, source reading fails, or
    /// `on_block` returns an error.
    pub fn convolve<S, G>(
        &mut self,
        source: &mut S,
        kernel: &[F],
        block_size: usize,
        mut on_block: G,
    ) -> Result<u64, SpectralError>
    where
        S: SampleChunkSource<F>,
        G: FnMut(&[F]) -> Result<(), SpectralError>,
    {
        let mut conv = PartitionedConvolver::<F>::new(kernel, block_size)?;
        let bs = conv.block_size();
        let mut in_block = vec![F::ZERO; bs];
        let mut out_block = vec![F::ZERO; bs];
        let mut filled = 0usize;
        let mut total_in = 0u64;

        loop {
            let n_read = source.next_chunk(&mut self.chunk_buf)?;
            if n_read == 0 {
                break;
            }

            total_in += n_read as u64;
            let mut pos = 0usize;

            while pos < n_read {
                if filled == 0 && pos + bs <= n_read {
                    conv.process_block_with(
                        &self.chunk_buf[pos..pos + bs],
                        &mut out_block,
                        &mut self.workspace,
                    )?;
                    on_block(&out_block)?;
                    pos += bs;
                    continue;
                }

                let take = (bs - filled).min(n_read - pos);
                in_block[filled..filled + take].copy_from_slice(&self.chunk_buf[pos..pos + take]);
                filled += take;
                pos += take;

                if filled == bs {
                    conv.process_block_with(&in_block, &mut out_block, &mut self.workspace)?;
                    on_block(&out_block)?;
                    filled = 0;
                }
            }
        }

        if total_in == 0 {
            return Ok(0);
        }

        let total_out = total_in + (kernel.len().saturating_sub(1)) as u64;
        let mut emitted = (total_in / (bs as u64)) * (bs as u64);

        // Flush any partial final input block + zero-padded convolution tail.
        if filled > 0 {
            in_block[filled..].fill(F::ZERO);
            conv.process_block_with(&in_block, &mut out_block, &mut self.workspace)?;
            let take = ((total_out - emitted).min(bs as u64)) as usize;
            if take > 0 {
                on_block(&out_block[..take])?;
                emitted += take as u64;
            }
        }

        in_block.fill(F::ZERO);
        while emitted < total_out {
            conv.process_block_with(&in_block, &mut out_block, &mut self.workspace)?;
            let take = ((total_out - emitted).min(bs as u64)) as usize;
            on_block(&out_block[..take])?;
            emitted += take as u64;
        }

        Ok(emitted)
    }

    /// Stream SerDes eye folding and Dual-Dirac jitter / BER@1e-12 accumulation over an
    /// arbitrary-length [`SampleChunkSource`] in strictly bounded memory (`O(chunk_len +
    /// max_stored_crossings + eye_bins)`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError`] if `opts`, `threshold`, or `[v_min, v_max]` is invalid, source
    /// reading fails, or fewer than 16 threshold crossings are observed.
    pub fn serdes_eye<S: SampleChunkSource<F>>(
        &mut self,
        source: &mut S,
        opts: &SerdesEyeOptions,
        threshold: f64,
        v_min: f64,
        v_max: f64,
    ) -> Result<SerdesEyeReport, SpectralError> {
        let mut acc = SerdesEyeAccumulator::new(opts, threshold, v_min, v_max)?;

        loop {
            let n_read = source.next_chunk(&mut self.chunk_buf)?;
            if n_read == 0 {
                break;
            }
            acc.push_chunk(&self.chunk_buf[..n_read])?;
        }

        acc.finish()
    }
}
