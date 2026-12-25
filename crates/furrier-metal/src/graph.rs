//! Composable single-`MTLCommandBuffer` compute-graph encoder (`MetalFftGraph`) for chaining
//! multiple GPU FFT, RFFT, 2D/3D, DCT/DST, convolution, spectral, and Harmonic Balance torus
//! transforms with zero intermediate CPU synchronization stalls.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use gemmstone_metal::{MetalContext, MetalError};

use crate::MetalFftError;
use crate::plan1d::PassRecorder;

/// Composable async command-graph encoder that records compute passes from any number of
/// `furrier-metal` plans and submits them in a single `MTLCommandBuffer`.
///
/// Chaining transforms through `encode_*_shared` methods avoids intermediate CPU-GPU
/// synchronization stalls and allows reusing a single scratch [`crate::SharedMetalBuffer`] across
/// sequential passes (Metal executes compute passes in a command buffer strictly in recorded order
/// with automatic memory coherence between passes).
///
/// Because every recorded pass borrows its [`crate::SharedMetalBuffer`]s for lifetime `'b`, a
/// recorded graph may also be replayed multiple times via [`Self::execute`] without re-encoding.
///
/// ```rust
/// use furrier_core::{Direction, Normalization};
/// use furrier_metal::{MetalContext, MetalFftGraph, MetalFftPlan};
///
/// if let Some(ctx) = MetalContext::global() {
///     let plan = MetalFftPlan::<f32>::new(64).unwrap();
///     let mut buf = ctx.alloc_shared::<[f32; 2]>(64).unwrap();
///     buf.as_mut_slice::<[f32; 2]>(64)[0] = [1.0, 0.0];
///
///     let mut graph = MetalFftGraph::new().unwrap();
///     plan.encode_shared(&buf, None, 1, Direction::Forward, Normalization::Unnormalized, &mut graph)
///         .unwrap();
///     plan.encode_shared(&buf, None, 1, Direction::Inverse, Normalization::Normalized, &mut graph)
///         .unwrap();
///     assert!(graph.pass_count() >= 2);
///
///     // SAFETY: No CPU slice borrows `buf` during GPU execution.
///     unsafe { graph.execute().unwrap() };
///
///     assert!((buf.as_slice::<[f32; 2]>(64)[0][0] - 1.0).abs() < 1e-5);
/// }
/// ```
pub struct MetalFftGraph<'b> {
    ctx: &'static MetalContext,
    rec: PassRecorder<'b>,
}

impl fmt::Debug for MetalFftGraph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalFftGraph")
            .field("pass_count", &self.rec.len())
            .finish()
    }
}

impl<'b> MetalFftGraph<'b> {
    /// Construct an empty command graph bound to [`MetalContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Unavailable`] if no Metal GPU device is available.
    pub fn new() -> Result<Self, MetalFftError> {
        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        Ok(Self::with_context(ctx))
    }

    /// Construct an empty command graph bound to `ctx`.
    #[must_use]
    pub fn with_context(ctx: &'static MetalContext) -> Self {
        Self {
            ctx,
            rec: PassRecorder::new(),
        }
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    /// Number of Metal compute passes currently recorded in this graph.
    #[must_use]
    #[inline]
    pub fn pass_count(&self) -> usize {
        self.rec.len()
    }

    /// Returns `true` if no compute passes have been recorded.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rec.is_empty()
    }

    /// Discard all recorded compute passes, retaining allocated pass storage for reuse.
    pub fn clear(&mut self) {
        self.rec.clear();
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer` and wait for completion.
    ///
    /// The recorded passes are preserved after execution so the graph may be replayed; use
    /// [`Self::execute_and_clear`] for one-shot graphs.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any
    /// [`crate::SharedMetalBuffer`] bound into this graph while GPU execution is in progress.
    pub unsafe fn execute(&self) -> Result<(), MetalFftError> {
        // SAFETY: Buffer sizes and per-pass aliasing invariants were checked during `encode_*`;
        // exclusive CPU/GPU synchronization is upheld by the caller.
        unsafe { self.rec.execute(self.ctx)? };

        Ok(())
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer`, wait for completion,
    /// and clear all recorded passes on success.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any
    /// [`crate::SharedMetalBuffer`] bound into this graph while GPU execution is in progress.
    pub unsafe fn execute_and_clear(&mut self) -> Result<(), MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.execute()? };
        self.clear();

        Ok(())
    }

    #[inline]
    pub(crate) fn recorder_mut(&mut self) -> &mut PassRecorder<'b> {
        &mut self.rec
    }
}
