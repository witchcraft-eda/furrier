//! Reusable grow-only HIP VRAM, pinned-host DMA staging, and [`HipFlight`] workspace
//! eliminating steady-state allocations across repeated GPU FFT and spectral transforms.
#![forbid(unsafe_code)]

use std::fmt;

use cauldrun_hip::{HipBuffer, HipContext, HipError, HipFlight, PinnedHostBuffer};

use crate::HipFftError;

/// Grow-only pool of VRAM [`HipBuffer`]s, pinned-host [`PinnedHostBuffer`] DMA buffers,
/// and a dedicated asynchronous [`HipFlight`] stream.
///
/// Passing `&mut HipWorkspace` to `*_with` methods eliminates repeated `hipMalloc` /
/// `hipHostMalloc` overhead across steady-state transforms and enables asynchronous H2D /
/// compute / D2H pipelining.
pub struct HipWorkspace {
    ctx: &'static HipContext,
    flight: HipFlight,
    dev_primary: Option<HipBuffer>,
    dev_secondary: Option<HipBuffer>,
    dev_scratch: Option<HipBuffer>,
    pin_in: Option<PinnedHostBuffer>,
    pin_out: Option<PinnedHostBuffer>,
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
        Ok(Self {
            ctx,
            flight,
            dev_primary: None,
            dev_secondary: None,
            dev_scratch: None,
            pin_in: None,
            pin_out: None,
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

    #[inline]
    pub(crate) fn set_last_gpu_ms(&mut self, ms: Option<f32>) {
        self.last_gpu_ms = ms;
    }

    /// Total allocated VRAM capacity held across pooled device buffers, in bytes.
    #[must_use]
    pub fn device_capacity_bytes(&self) -> usize {
        self.dev_primary.as_ref().map_or(0, HipBuffer::byte_len)
            + self.dev_secondary.as_ref().map_or(0, HipBuffer::byte_len)
            + self.dev_scratch.as_ref().map_or(0, HipBuffer::byte_len)
    }

    /// Total allocated pinned-host DMA staging capacity, in bytes.
    #[must_use]
    pub fn pinned_capacity_bytes(&self) -> usize {
        self.pin_in.as_ref().map_or(0, PinnedHostBuffer::byte_len)
            + self.pin_out.as_ref().map_or(0, PinnedHostBuffer::byte_len)
    }

    /// Release all pooled VRAM and pinned-host buffers back to the HIP runtime.
    pub fn clear(&mut self) {
        self.dev_primary = None;
        self.dev_secondary = None;
        self.dev_scratch = None;
        self.pin_in = None;
        self.pin_out = None;
        self.last_gpu_ms = None;
    }

    fn ensure_dev<'a>(
        ctx: &'static HipContext,
        slot: &'a mut Option<HipBuffer>,
        bytes: usize,
    ) -> Result<&'a mut HipBuffer, HipFftError> {
        let need = match slot {
            Some(buf) => buf.logical_bytes() < bytes,
            None => true,
        };
        if need {
            *slot = Some(ctx.alloc_device_bytes(bytes.max(1))?);
        }
        Ok(slot.as_mut().expect("allocated above"))
    }

    fn ensure_pin<'a>(
        ctx: &'static HipContext,
        slot: &'a mut Option<PinnedHostBuffer>,
        bytes: usize,
    ) -> Result<&'a mut PinnedHostBuffer, HipFftError> {
        let need = match slot {
            Some(buf) => buf.logical_bytes() < bytes,
            None => true,
        };
        if need {
            *slot = Some(ctx.alloc_pinned_bytes(bytes.max(1))?);
        }
        Ok(slot.as_mut().expect("allocated above"))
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
        let pin = Self::ensure_pin(self.ctx, &mut self.pin_in, data_bytes)?;
        let dev = Self::ensure_dev(self.ctx, &mut self.dev_primary, data_bytes)?;
        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_dev(
                self.ctx,
                &mut self.dev_scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };
        Ok((&self.flight, pin, dev, scratch))
    }

    /// Acquire `(flight, pin_in, pin_out, dev_primary, dev_secondary, Option<dev_scratch>)`
    /// for out-of-place host transforms (RFFT, IRFFT, STFT, Welch, Convolver, NUFFT).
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
        let pin_in = Self::ensure_pin(self.ctx, &mut self.pin_in, in_bytes)?;
        let pin_out = Self::ensure_pin(self.ctx, &mut self.pin_out, out_bytes)?;
        let dev_p = Self::ensure_dev(self.ctx, &mut self.dev_primary, dev_primary_bytes)?;
        let dev_s = Self::ensure_dev(self.ctx, &mut self.dev_secondary, dev_secondary_bytes)?;
        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_dev(
                self.ctx,
                &mut self.dev_scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };
        Ok((&self.flight, pin_in, pin_out, dev_p, dev_s, scratch))
    }
}
