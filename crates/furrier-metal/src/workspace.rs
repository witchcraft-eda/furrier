//! Reusable grow-only Unified-Memory [`SharedMetalBuffer`] workspace for zero steady-state
//! GPU buffer allocations across host-slice transforms.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use cauldrun_metal::{MetalContext, MetalError, SharedMetalBuffer};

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
}

impl fmt::Debug for MetalWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalWorkspace")
            .field("capacity_bytes", &self.capacity_bytes())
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
        }
    }

    /// Total allocated Unified-Memory capacity held across pooled buffers, in bytes.
    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.primary.as_ref().map_or(0, SharedMetalBuffer::byte_len)
            + self
                .secondary
                .as_ref()
                .map_or(0, SharedMetalBuffer::byte_len)
            + self.scratch.as_ref().map_or(0, SharedMetalBuffer::byte_len)
    }

    /// Release all pooled GPU buffers back to the OS.
    pub fn clear(&mut self) {
        self.primary = None;
        self.secondary = None;
        self.scratch = None;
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
