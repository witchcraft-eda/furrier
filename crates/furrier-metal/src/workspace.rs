//! Reusable grow-only Unified-Memory [`SharedMetalBuffer`] workspace for zero steady-state
//! GPU buffer allocations across host-slice transforms.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use cauldrun_metal::{
    MetalContext, MetalDispatchReceipt, MetalError, MetalQueueKind, SharedMetalBuffer,
};

use crate::MetalFftError;

/// Grow-only pool of Unified-Memory [`SharedMetalBuffer`] staging and scratch buffers.
///
/// Pass `&mut MetalWorkspace` to `*_with` methods on [`crate::MetalFftPlan`],
/// [`crate::MetalRfftPlan`], [`crate::MetalFftPlan2D`], and [`crate::MetalRfftPlan2D`]
/// to eliminate repeated `MTLBuffer` page allocations across repeated transforms.
pub struct MetalWorkspace {
    ctx: &'static MetalContext,
    primary: Option<SharedMetalBuffer>,
    secondary: Option<SharedMetalBuffer>,
    scratch: Option<SharedMetalBuffer>,
    extra: [Option<SharedMetalBuffer>; 4],
    queue_kind: Option<MetalQueueKind>,
    last_receipt: Option<MetalDispatchReceipt>,
}

impl fmt::Debug for MetalWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalWorkspace")
            .field("capacity_bytes", &self.capacity_bytes())
            .field("queue_kind", &self.queue_kind)
            .field("last_gpu_elapsed_ns", &self.last_gpu_elapsed_ns())
            .finish()
    }
}

impl MetalWorkspace {
    /// Create an empty GPU workspace bound to [`MetalContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if no Metal GPU device is available.
    pub fn new() -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Ok(Self::with_context(ctx))
    }

    /// Create an empty GPU workspace bound to `ctx`.
    #[must_use]
    pub const fn with_context(ctx: &'static MetalContext) -> Self {
        Self {
            ctx,
            primary: None,
            secondary: None,
            scratch: None,
            extra: [None, None, None, None],
            queue_kind: None,
            last_receipt: None,
        }
    }

    /// Pin workspace dispatches onto an explicit dedicated Metal hardware command queue
    /// ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]).
    #[must_use]
    #[inline]
    pub const fn with_queue_kind(mut self, queue_kind: MetalQueueKind) -> Self {
        self.queue_kind = Some(queue_kind);
        self
    }

    /// Override (or clear with `None` to follow ambient scheduler priority) the dedicated Metal
    /// command queue used by workspace-backed dispatches.
    #[inline]
    pub const fn set_queue_kind(&mut self, queue_kind: Option<MetalQueueKind>) {
        self.queue_kind = queue_kind;
    }

    /// Configured explicit [`MetalQueueKind`], or `None` when following ambient scheduler priority.
    #[must_use]
    #[inline]
    pub const fn queue_kind(&self) -> Option<MetalQueueKind> {
        self.queue_kind
    }

    /// Timing receipt recorded by the most recent synchronized workspace dispatch, if any.
    #[must_use]
    #[inline]
    pub const fn last_receipt(&self) -> Option<MetalDispatchReceipt> {
        self.last_receipt
    }

    /// Hardware GPU execution time in nanoseconds from the most recent synchronized dispatch,
    /// using [`MetalDispatchReceipt::hardware_gpu_elapsed_ns`] (`MTLCounterSampleBuffer` timestamp
    /// counters with `GPUStartTime`/`GPUEndTime` fallback).
    #[must_use]
    #[inline]
    pub fn last_gpu_elapsed_ns(&self) -> Option<u64> {
        self.last_receipt
            .and_then(|receipt| receipt.hardware_gpu_elapsed_ns())
    }

    #[inline]
    pub(crate) const fn record_receipt(&mut self, receipt: MetalDispatchReceipt) {
        self.last_receipt = Some(receipt);
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub const fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Acquire a pooled scratch [`SharedMetalBuffer`] of at least `bytes` logical capacity.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if buffer allocation fails.
    pub fn scratch_buffer(
        &mut self,
        bytes: usize,
    ) -> Result<&mut SharedMetalBuffer, MetalFftError> {
        Self::ensure_slot(self.ctx, &mut self.scratch, bytes)
    }

    /// Total allocated Unified-Memory capacity held across pooled buffers, in bytes.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        let base = self.primary.as_ref().map_or(0, SharedMetalBuffer::byte_len)
            + self
                .secondary
                .as_ref()
                .map_or(0, SharedMetalBuffer::byte_len)
            + self.scratch.as_ref().map_or(0, SharedMetalBuffer::byte_len);

        let extras: usize = self
            .extra
            .iter()
            .map(|s| s.as_ref().map_or(0, SharedMetalBuffer::byte_len))
            .sum();

        base + extras
    }

    /// Release all pooled GPU buffers back to the OS.
    pub fn clear(&mut self) {
        self.primary = None;
        self.secondary = None;
        self.scratch = None;
        self.extra = [None, None, None, None];
        self.last_receipt = None;
    }

    fn ensure_slot<'a>(
        ctx: &'static MetalContext,
        slot: &'a mut Option<SharedMetalBuffer>,
        bytes: usize,
    ) -> Result<&'a mut SharedMetalBuffer, MetalFftError> {
        let need_alloc = match slot {
            Some(buf) => buf.logical_bytes() < bytes,
            None => true,
        };

        if need_alloc {
            *slot = Some(ctx.alloc_shared_bytes(bytes.max(1))?);
        }

        Ok(slot.as_mut().expect("allocated above"))
    }

    pub(crate) fn ensure_scratch(
        &mut self,
        bytes: usize,
    ) -> Result<&mut SharedMetalBuffer, MetalFftError> {
        Self::ensure_slot(self.ctx, &mut self.scratch, bytes)
    }

    /// Acquire four disjoint pooled staging buffers plus the transient arena buffer (`scratch`)
    /// for zero-allocation steady-state NUFFT execution.
    pub(crate) fn acquire_nufft_staging_and_arena(
        &mut self,
        b0: usize,
        b1: usize,
        b2: usize,
        b3: usize,
        arena_bytes: usize,
    ) -> Result<
        (
            &mut SharedMetalBuffer,
            &mut SharedMetalBuffer,
            &mut SharedMetalBuffer,
            &mut SharedMetalBuffer,
            &mut SharedMetalBuffer,
        ),
        MetalFftError,
    > {
        let [s0, s1, s2, s3] = &mut self.extra;
        let buf0 = Self::ensure_slot(self.ctx, s0, b0)?;
        let buf1 = Self::ensure_slot(self.ctx, s1, b1)?;
        let buf2 = Self::ensure_slot(self.ctx, s2, b2)?;
        let buf3 = Self::ensure_slot(self.ctx, s3, b3)?;
        let arena = Self::ensure_slot(self.ctx, &mut self.scratch, arena_bytes)?;

        Ok((buf0, buf1, buf2, buf3, arena))
    }

    pub(crate) fn acquire_primary_and_scratch(
        &mut self,
        primary_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<(&mut SharedMetalBuffer, Option<&mut SharedMetalBuffer>), MetalFftError> {
        let primary = Self::ensure_slot(self.ctx, &mut self.primary, primary_bytes)?;

        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_slot(
                self.ctx,
                &mut self.scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };

        Ok((primary, scratch))
    }

    pub(crate) fn acquire_io_and_scratch(
        &mut self,
        primary_bytes: usize,
        secondary_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<
        (
            &mut SharedMetalBuffer,
            &mut SharedMetalBuffer,
            Option<&mut SharedMetalBuffer>,
        ),
        MetalFftError,
    > {
        let primary = Self::ensure_slot(self.ctx, &mut self.primary, primary_bytes)?;
        let secondary = Self::ensure_slot(self.ctx, &mut self.secondary, secondary_bytes)?;

        let scratch = if scratch_bytes > 0 {
            Some(Self::ensure_slot(
                self.ctx,
                &mut self.scratch,
                scratch_bytes,
            )?)
        } else {
            None
        };

        Ok((primary, secondary, scratch))
    }
}
