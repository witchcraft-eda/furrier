//! Reusable grow-only HIP VRAM, pinned-host DMA staging, and [`HipFlight`] workspace
//! backed by [`HipArena`] power-of-two slab pooling to eliminate steady-state `hipMalloc` /
//! `hipHostMalloc` stalls across repeated GPU FFT and spectral transforms.
#![forbid(unsafe_code)]

use std::fmt;
use std::ops::{Deref, DerefMut};

use cauldrun_hip::{
    HipArena, HipBuffer, HipBufferLease, HipContext, HipError, HipFlight,
    HipTripleBufferedPipeline, PinnedBufferLease, PinnedHostBuffer,
};

use crate::HipFftError;

enum DevSlot {
    Arena(HipBufferLease<'static>),
    Owned(HipBuffer),
}

impl Deref for DevSlot {
    type Target = HipBuffer;
    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Arena(l) => l,
            Self::Owned(b) => b,
        }
    }
}

impl DerefMut for DevSlot {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Arena(l) => l,
            Self::Owned(b) => b,
        }
    }
}

enum PinSlot {
    Arena(PinnedBufferLease<'static>),
    Owned(PinnedHostBuffer),
}

impl Deref for PinSlot {
    type Target = PinnedHostBuffer;
    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Arena(l) => l,
            Self::Owned(b) => b,
        }
    }
}

impl DerefMut for PinSlot {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Arena(l) => l,
            Self::Owned(b) => b,
        }
    }
}

/// Grow-only pool of VRAM [`HipBuffer`]s, pinned-host [`PinnedHostBuffer`] DMA buffers,
/// and a dedicated asynchronous [`HipFlight`] stream.
///
/// When bound to [`HipContext::global`], leases power-of-two slabs from [`HipArena::global`] so
/// even transient workspaces avoid `hipMalloc` / `hipHostMalloc` synchronization stalls.
pub struct HipWorkspace {
    ctx: &'static HipContext,
    arena: Option<&'static HipArena>,
    flight: HipFlight,
    dev_primary: Option<DevSlot>,
    dev_secondary: Option<DevSlot>,
    dev_scratch: Option<DevSlot>,
    pin_in: Option<PinSlot>,
    pin_out: Option<PinSlot>,
    stream_pipeline: Option<HipTripleBufferedPipeline>,
    last_gpu_ms: Option<f32>,
}

impl fmt::Debug for HipWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipWorkspace")
            .field("device_bytes", &self.device_capacity_bytes())
            .field("pinned_bytes", &self.pinned_capacity_bytes())
            .field("last_gpu_ms", &self.last_gpu_ms)
            .finish()
    }
}

impl HipWorkspace {
    /// Create an empty GPU workspace bound to [`HipContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] (`HipError::Unavailable`) if no HIP GPU is active or
    /// `CAULDRUN_DISABLE_HIP=1` is set.
    pub fn new() -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context(ctx)
    }

    /// Create an empty GPU workspace bound to `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if creating the dedicated [`HipFlight`] fails.
    pub fn with_context(ctx: &'static HipContext) -> Result<Self, HipFftError> {
        let flight = ctx.create_flight()?;
        let arena = HipArena::global().filter(|a| a.context().device_id() == ctx.device_id());
        Ok(Self {
            ctx,
            arena,
            flight,
            dev_primary: None,
            dev_secondary: None,
            dev_scratch: None,
            pin_in: None,
            pin_out: None,
            stream_pipeline: None,
            last_gpu_ms: None,
        })
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Borrow the workspace's dedicated [`HipFlight`] stream.
    #[must_use]
    #[inline]
    pub fn flight(&self) -> &HipFlight {
        &self.flight
    }

    /// GPU elapsed time in milliseconds recorded on the most recent synchronized transform, if any.
    #[must_use]
    #[inline]
    pub fn last_gpu_ms(&self) -> Option<f32> {
        self.last_gpu_ms
    }

    /// Hardware GPU elapsed time in nanoseconds recorded on the most recent synchronized
    /// transform (`hipEventElapsedTime`), or `None` if unavailable.
    #[must_use]
    #[inline]
    pub fn last_gpu_elapsed_ns(&self) -> Option<u64> {
        self.last_gpu_ms.and_then(|ms| {
            if ms.is_finite() && ms > 0.0 {
                let ns = (f64::from(ms) * 1e6).round();
                Some(ns.clamp(1.0, u64::MAX as f64) as u64)
            } else {
                None
            }
        })
    }

    #[inline]
    pub(crate) fn set_last_gpu_ms(&mut self, ms: Option<f32>) {
        self.last_gpu_ms = ms;
    }

    /// Total allocated VRAM capacity held across pooled device buffers, in bytes.
    #[must_use]
    pub fn device_capacity_bytes(&self) -> usize {
        self.dev_primary.as_deref().map_or(0, HipBuffer::byte_len)
            + self.dev_secondary.as_deref().map_or(0, HipBuffer::byte_len)
            + self.dev_scratch.as_deref().map_or(0, HipBuffer::byte_len)
    }

    /// Total allocated pinned-host DMA staging capacity, in bytes.
    #[must_use]
    pub fn pinned_capacity_bytes(&self) -> usize {
        self.pin_in.as_deref().map_or(0, PinnedHostBuffer::byte_len)
            + self
                .pin_out
                .as_deref()
                .map_or(0, PinnedHostBuffer::byte_len)
    }

    /// Release all pooled VRAM, pinned-host, and streaming pipeline buffers back to the arena / HIP runtime.
    pub fn clear(&mut self) {
        self.dev_primary = None;
        self.dev_secondary = None;
        self.dev_scratch = None;
        self.pin_in = None;
        self.pin_out = None;
        self.stream_pipeline = None;
        self.last_gpu_ms = None;
    }

    fn ensure_dev<'a>(
        ctx: &'static HipContext,
        arena: Option<&'static HipArena>,
        slot: &'a mut Option<DevSlot>,
        bytes: usize,
    ) -> Result<&'a mut HipBuffer, HipFftError> {
        let need = match slot {
            Some(buf) => buf.logical_bytes() < bytes,
            None => true,
        };
        if need {
            // Return old lease before acquiring new slab so arena can reuse or respect LRU caps.
            *slot = None;
            let req = bytes.max(1);
            *slot = Some(if let Some(a) = arena {
                DevSlot::Arena(a.lease_device_bytes(req)?)
            } else {
                DevSlot::Owned(ctx.alloc_device_bytes(req)?)
            });
        }
        Ok(slot.as_deref_mut().expect("allocated above"))
    }

    fn ensure_pin<'a>(
        ctx: &'static HipContext,
        arena: Option<&'static HipArena>,
        slot: &'a mut Option<PinSlot>,
        bytes: usize,
    ) -> Result<&'a mut PinnedHostBuffer, HipFftError> {
        let need = match slot {
            Some(buf) => buf.logical_bytes() < bytes,
            None => true,
        };
        if need {
            *slot = None;
            let req = bytes.max(1);
            *slot = Some(if let Some(a) = arena {
                PinSlot::Arena(a.lease_pinned_bytes(req)?)
            } else {
                PinSlot::Owned(ctx.alloc_pinned_bytes(req)?)
            });
        }
        Ok(slot.as_deref_mut().expect("allocated above"))
    }

    /// Ensure the workspace's reusable VRAM scratch buffer holds at least `bytes` bytes and
    /// return a shared reference alongside the workspace's dedicated [`HipFlight`].
    pub(crate) fn acquire_graph_arena(
        &mut self,
        bytes: usize,
    ) -> Result<(&HipFlight, Option<&HipBuffer>), HipFftError> {
        let arena = if bytes > 0 {
            Some(&*Self::ensure_dev(
                self.ctx,
                self.arena,
                &mut self.dev_scratch,
                bytes,
            )?)
        } else {
            None
        };
        Ok((&self.flight, arena))
    }

    /// Ensure the workspace's reusable VRAM scratch buffer holds at least `bytes` bytes.
    pub(crate) fn ensure_scratch(&mut self, bytes: usize) -> Result<&HipBuffer, HipFftError> {
        Ok(&*Self::ensure_dev(
            self.ctx,
            self.arena,
            &mut self.dev_scratch,
            bytes,
        )?)
    }

    /// Acquire `(flight, pin_in, dev_primary, Option<dev_scratch>)` for in-place host transforms.
    pub(crate) fn acquire_inplace(
        &mut self,
        data_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<
        (
            &HipFlight,
            &mut PinnedHostBuffer,
            &mut HipBuffer,
            Option<&mut HipBuffer>,
        ),
        HipFftError,
    > {
        let pin = Self::ensure_pin(self.ctx, self.arena, &mut self.pin_in, data_bytes)?;
        let dev = Self::ensure_dev(self.ctx, self.arena, &mut self.dev_primary, data_bytes)?;
        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_dev(
                self.ctx,
                self.arena,
                &mut self.dev_scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };
        Ok((&self.flight, pin, dev, scratch))
    }

    /// Acquire `(flight, pin_in, pin_out, dev_primary, dev_secondary, Option<dev_scratch>)`
    /// for out-of-place host transforms (RFFT, IRFFT, STFT, Welch, Convolver, NUFFT, Torus).
    #[allow(clippy::type_complexity)]
    pub(crate) fn acquire_io(
        &mut self,
        in_bytes: usize,
        out_bytes: usize,
        dev_primary_bytes: usize,
        dev_secondary_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<
        (
            &HipFlight,
            &mut PinnedHostBuffer,
            &mut PinnedHostBuffer,
            &mut HipBuffer,
            &mut HipBuffer,
            Option<&mut HipBuffer>,
        ),
        HipFftError,
    > {
        let pin_in = Self::ensure_pin(self.ctx, self.arena, &mut self.pin_in, in_bytes)?;
        let pin_out = Self::ensure_pin(self.ctx, self.arena, &mut self.pin_out, out_bytes)?;
        let dev_p = Self::ensure_dev(
            self.ctx,
            self.arena,
            &mut self.dev_primary,
            dev_primary_bytes,
        )?;
        let dev_s = Self::ensure_dev(
            self.ctx,
            self.arena,
            &mut self.dev_secondary,
            dev_secondary_bytes,
        )?;
        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_dev(
                self.ctx,
                self.arena,
                &mut self.dev_scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };
        Ok((&self.flight, pin_in, pin_out, dev_p, dev_s, scratch))
    }

    /// Acquire a reusable grow-only 3-stream [`HipTripleBufferedPipeline`] plus optional
    /// arena-pooled VRAM scratch buffer, avoiding per-call `hipHostMalloc`/`hipStreamCreate` stalls.
    pub(crate) fn acquire_streaming(
        &mut self,
        in_bytes: usize,
        out_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<(&mut HipTripleBufferedPipeline, Option<&mut HipBuffer>), HipFftError> {
        let req_in = in_bytes.max(1);
        let req_out = out_bytes.max(1);
        let need_new = match &self.stream_pipeline {
            Some(p) => p.input_bytes() < req_in || p.output_bytes() < req_out,
            None => true,
        };
        if need_new {
            let (prev_in, prev_out) = self
                .stream_pipeline
                .as_ref()
                .map_or((0, 0), |p| (p.input_bytes(), p.output_bytes()));
            self.stream_pipeline = None;
            self.stream_pipeline = Some(HipTripleBufferedPipeline::new(
                self.ctx,
                req_in.max(prev_in),
                req_out.max(prev_out),
            )?);
        }
        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_dev(
                self.ctx,
                self.arena,
                &mut self.dev_scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };
        Ok((
            self.stream_pipeline.as_mut().expect("allocated above"),
            scratch,
        ))
    }

    /// Borrow the workspace's dedicated [`HipFlight`] and a pooled VRAM scratch buffer of at
    /// least `scratch_bytes` capacity.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if allocating/leasing the scratch buffer fails.
    pub fn flight_and_scratch(
        &mut self,
        scratch_bytes: usize,
    ) -> Result<(&HipFlight, &mut HipBuffer), HipFftError> {
        let scratch = Self::ensure_dev(self.ctx, self.arena, &mut self.dev_scratch, scratch_bytes)?;
        Ok((&self.flight, scratch))
    }

    /// Borrow the workspace's dedicated [`HipFlight`] and an optional pooled VRAM scratch buffer
    /// (`Some` when `scratch_bytes > 0`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if allocating/leasing the scratch buffer fails.
    pub fn flight_and_opt_scratch(
        &mut self,
        scratch_bytes: usize,
    ) -> Result<(&HipFlight, Option<&mut HipBuffer>), HipFftError> {
        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_dev(
                self.ctx,
                self.arena,
                &mut self.dev_scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };
        Ok((&self.flight, scratch))
    }
}
