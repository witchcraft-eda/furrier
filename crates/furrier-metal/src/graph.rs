//! Composable single-`MTLCommandBuffer` compute-graph encoder (`MetalFftGraph`) with
//! liveness-interval transient buffer aliasing for chaining multiple GPU FFT, RFFT, 2D/3D,
//! DCT/DST, convolution, spectral, and Harmonic Balance torus transforms with zero intermediate
//! CPU synchronization stalls.

#![deny(unsafe_op_in_unsafe_fn)]

use std::fmt;

use cauldrun_metal::{
    MetalContext, MetalDispatchReceipt, MetalError, MetalFlight, MetalQueueKind, SharedMetalBuffer,
};
use cauldrun_scheduler::JobPriority;
use furrier_core::{Direction, FftError};

use crate::MetalFftError;
use crate::channelizer::MetalChannelizer;
use crate::conv::MetalConvolver;
use crate::czt::MetalCztPlan;
use crate::msl::{MetalFftKernels, RfftParams};
use crate::nufft::MetalNufftPlan1D;
use crate::plan1d::{
    ParamBox, PassBufferBinding, PassRecorder, PreparedPasses, queue_kind_to_priority, to_u32,
};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::spectral::{MetalStftPlan, MetalWelchPlan};
use crate::workspace::MetalWorkspace;

/// Opaque handle to a graph-managed transient GPU buffer allocated via
/// [`MetalFftGraph::alloc_transient`].
///
/// Transient buffers do not allocate GPU memory immediately. Instead, [`MetalFftGraph`] tracks the
/// `[first_pass, last_pass]` liveness interval of every transient buffer across all recorded
/// passes and packs non-overlapping transients into a single 256-byte-aligned backing arena when
/// executed via [`MetalFftGraph::execute_with_workspace`] or [`MetalFftGraph::execute_with_arena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransientBuffer {
    pub(crate) graph_id: u64,
    pub(crate) id: u32,
    pub(crate) byte_len: usize,
}

impl TransientBuffer {
    /// Logical byte size requested when this transient buffer was declared.
    #[must_use]
    #[inline]
    pub const fn byte_len(self) -> usize {
        self.byte_len
    }
}

/// A buffer operand bound into a [`MetalFftGraph`]: either a caller-owned
/// [`SharedMetalBuffer`] or a graph-managed [`TransientBuffer`] aliased inside the graph's
/// transient arena.
#[derive(Clone, Copy)]
pub enum GraphBuffer<'b> {
    /// Caller-owned Unified-Memory [`SharedMetalBuffer`].
    External(&'b SharedMetalBuffer),
    /// Graph-managed [`TransientBuffer`] allocated from the same [`MetalFftGraph`].
    Transient(TransientBuffer),
}

impl fmt::Debug for GraphBuffer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::External(buf) => f
                .debug_tuple("External")
                .field(&buf.logical_bytes())
                .finish(),
            Self::Transient(t) => f.debug_tuple("Transient").field(t).finish(),
        }
    }
}

impl<'b> GraphBuffer<'b> {
    /// Logical byte capacity of this buffer operand.
    #[must_use]
    #[inline]
    pub fn logical_bytes(self) -> usize {
        match self {
            Self::External(buf) => buf.logical_bytes(),
            Self::Transient(t) => t.byte_len,
        }
    }

    /// Returns `true` if `self` and `other` refer to the same underlying buffer allocation.
    #[must_use]
    #[inline]
    pub fn same_backing(self, other: Self) -> bool {
        match (self, other) {
            (Self::External(a), Self::External(b)) => std::ptr::eq(a, b),
            (Self::Transient(a), Self::Transient(b)) => a.graph_id == b.graph_id && a.id == b.id,
            _ => false,
        }
    }
}

impl<'b> From<&'b SharedMetalBuffer> for GraphBuffer<'b> {
    #[inline]
    fn from(buf: &'b SharedMetalBuffer) -> Self {
        Self::External(buf)
    }
}

impl<'b> From<&'b mut SharedMetalBuffer> for GraphBuffer<'b> {
    #[inline]
    fn from(buf: &'b mut SharedMetalBuffer) -> Self {
        Self::External(buf)
    }
}

impl From<TransientBuffer> for GraphBuffer<'_> {
    #[inline]
    fn from(buf: TransientBuffer) -> Self {
        Self::Transient(buf)
    }
}

/// Scratch buffer policy passed to `encode_*_shared` methods on `furrier-metal` plans.
#[derive(Clone, Copy, Debug)]
pub enum GraphScratch<'b> {
    /// Automatically declare a graph-managed [`TransientBuffer`] when the operation requires
    /// scratch, allowing [`MetalFftGraph`] to alias non-overlapping scratches across operations
    /// inside a single arena buffer.
    Auto,
    /// Supply no scratch buffer (valid only when the operation requires `0` scratch bytes).
    None,
    /// Use an explicit external [`SharedMetalBuffer`] or [`TransientBuffer`] as scratch.
    Buffer(GraphBuffer<'b>),
}

impl<'b> From<Option<&'b SharedMetalBuffer>> for GraphScratch<'b> {
    #[inline]
    fn from(buf: Option<&'b SharedMetalBuffer>) -> Self {
        match buf {
            Some(b) => Self::Buffer(GraphBuffer::External(b)),
            None => Self::None,
        }
    }
}

impl<'b> From<&'b SharedMetalBuffer> for GraphScratch<'b> {
    #[inline]
    fn from(buf: &'b SharedMetalBuffer) -> Self {
        Self::Buffer(GraphBuffer::External(buf))
    }
}

impl<'b> From<&'b mut SharedMetalBuffer> for GraphScratch<'b> {
    #[inline]
    fn from(buf: &'b mut SharedMetalBuffer) -> Self {
        Self::Buffer(GraphBuffer::External(buf))
    }
}

impl From<TransientBuffer> for GraphScratch<'_> {
    #[inline]
    fn from(buf: TransientBuffer) -> Self {
        Self::Buffer(GraphBuffer::Transient(buf))
    }
}

impl<'b> From<GraphBuffer<'b>> for GraphScratch<'b> {
    #[inline]
    fn from(buf: GraphBuffer<'b>) -> Self {
        Self::Buffer(buf)
    }
}

/// Placement of a single live [`TransientBuffer`] inside a [`MetalFftGraph`]'s aliased arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientAllocation {
    /// Transient buffer handle.
    pub buffer: TransientBuffer,
    /// 256-byte-aligned byte offset inside the backing arena buffer.
    pub offset: usize,
    /// 256-byte-aligned size reserved for this transient buffer.
    pub aligned_bytes: usize,
    /// First compute pass index (inclusive) referencing this transient buffer.
    pub first_pass: usize,
    /// Last compute pass index (inclusive) referencing this transient buffer.
    pub last_pass: usize,
}

/// Computed liveness-interval memory plan for all live transient buffers in a [`MetalFftGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransientMemoryPlan {
    pub(crate) peak_bytes: usize,
    pub(crate) unaliased_bytes: usize,
    pub(crate) allocations: Vec<TransientAllocation>,
}

impl TransientMemoryPlan {
    /// Total arena size in bytes required after aliasing non-overlapping transients.
    #[must_use]
    #[inline]
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Sum of aligned byte sizes of all live transients if no aliasing were performed.
    #[must_use]
    #[inline]
    pub fn unaliased_bytes(&self) -> usize {
        self.unaliased_bytes
    }

    /// Bytes saved by liveness-interval aliasing (`unaliased_bytes() - peak_bytes()`).
    #[must_use]
    #[inline]
    pub fn savings_bytes(&self) -> usize {
        self.unaliased_bytes.saturating_sub(self.peak_bytes)
    }

    /// Per-transient arena offsets and liveness intervals.
    #[must_use]
    #[inline]
    pub fn allocations(&self) -> &[TransientAllocation] {
        &self.allocations
    }

    /// Look up the assigned arena byte offset for `buffer`, or `None` if unused in recorded passes.
    #[must_use]
    pub fn offset_of(&self, buffer: TransientBuffer) -> Option<usize> {
        self.allocations
            .iter()
            .find(|a| a.buffer == buffer)
            .map(|a| a.offset)
    }
}

/// A resolved [`MetalFftGraph`] ready for synchronous execution or non-blocking asynchronous
/// [`MetalFlight`] submission.
///
/// Created by [`MetalFftGraph::prepare`], [`MetalFftGraph::prepare_with_arena`], or
/// [`MetalFftGraph::prepare_with_workspace`]. Because the prepared graph holds immutable borrows
/// to all bound [`SharedMetalBuffer`]s and any transient arena, calling [`Self::submit_async`]
/// returns a [`MetalFlight`] that keeps every GPU buffer borrowed until GPU completion.
pub struct PreparedMetalGraph<'a> {
    inner: PreparedPasses<'a>,
}

impl fmt::Debug for PreparedMetalGraph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedMetalGraph")
            .field("pass_count", &self.inner.len())
            .field(
                "uses_indirect_command_buffer",
                &self.inner.uses_indirect_command_buffer(),
            )
            .finish()
    }
}

impl<'a> PreparedMetalGraph<'a> {
    #[inline]
    pub(crate) const fn from_passes(inner: PreparedPasses<'a>) -> Self {
        Self { inner }
    }
}

impl PreparedMetalGraph<'_> {
    /// Number of Metal compute passes prepared for dispatch.
    #[must_use]
    #[inline]
    pub fn pass_count(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if no compute passes were recorded.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns `true` when this prepared graph replays via a pre-encoded hardware
    /// `MTLIndirectCommandBuffer`.
    #[must_use]
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.inner.uses_indirect_command_buffer()
    }

    /// Submit all prepared compute passes asynchronously in a single `MTLCommandBuffer`, returning
    /// an RAII [`MetalFlight`] handle for zero-stall CPU↔GPU overlap.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if Metal command-buffer submission or encoding fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any bound
    /// [`SharedMetalBuffer`] or transient arena until the returned [`MetalFlight`] completes.
    pub unsafe fn submit_async(&self) -> Result<MetalFlight<'_>, MetalFftError> {
        // SAFETY: Upheld by caller; `PreparedMetalGraph` holds all bound buffer references.
        unsafe { self.inner.submit_async() }
    }

    /// Submit all prepared compute passes synchronously and wait for GPU completion.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if Metal command-buffer execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute(&self) -> Result<(), MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.inner.execute() }
    }

    /// Submit all prepared compute passes synchronously and return hardware GPU + wall-clock timing.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if Metal command-buffer execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_timed(&self) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.inner.execute_timed() }
    }

    /// Submit all prepared compute passes synchronously on an explicit dedicated Metal hardware
    /// command queue ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]) and return
    /// hardware GPU + wall-clock timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if Metal command-buffer execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_on_queue(
        &self,
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.inner.execute_on_queue(queue_kind) }
    }

    /// Replay all prepared compute passes `iterations` consecutive times separated by GPU compute
    /// memory barriers inside a **single** `MTLCommandBuffer` and **single** compute command
    /// encoder (`MetalComputeGraph::execute_repeat`), returning hardware GPU timing telemetry.
    ///
    /// Eliminates mid-loop CPU submits for iterative GPU FFT / PDE / Harmonic Balance sweeps.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if Metal command-buffer execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_repeat(
        &self,
        iterations: usize,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.inner.execute_repeat(iterations) }
    }

    /// Replay all prepared compute passes `iterations` consecutive times inside a single
    /// `MTLCommandBuffer` on the dedicated hardware queue selected by `priority`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if Metal command-buffer execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_repeat_with_priority(
        &self,
        iterations: usize,
        priority: JobPriority,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe {
            self.inner
                .execute_repeat_with_priority(iterations, priority)
        }
    }
}

/// Composable async command-graph encoder that records compute passes from any number of
/// `furrier-metal` plans and submits them in a single `MTLCommandBuffer`.
///
/// Chaining transforms through `encode_*_shared` methods avoids intermediate CPU-GPU
/// synchronization stalls and supports automatic liveness-interval transient buffer aliasing:
/// declare intermediate tensors with [`Self::alloc_transient`] or pass [`GraphScratch::Auto`] for
/// operation scratch, then execute via [`Self::execute_with_workspace`] so non-overlapping
/// transients alias inside one Unified-Memory arena buffer.
///
/// Because every recorded pass borrows external [`SharedMetalBuffer`]s for lifetime `'b`, a
/// recorded graph may also be replayed multiple times without re-encoding.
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
            .field("peak_transient_bytes", &self.peak_transient_bytes())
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

    /// Declare a logical transient GPU buffer of `bytes` bytes scoped to this graph.
    ///
    /// The returned [`TransientBuffer`] can be passed wherever a [`GraphBuffer`] or
    /// [`GraphScratch`] is accepted. Its backing memory is aliased against all non-overlapping
    /// transients when executed via [`Self::execute_with_workspace`] or
    /// [`Self::execute_with_arena`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] (`SizeOverflow`) if 256-byte alignment overflows `usize`, or
    /// [`MetalFftError::ExceedsGpuLimit`] if the transient count exceeds `u32::MAX`.
    pub fn alloc_transient(&mut self, bytes: usize) -> Result<TransientBuffer, MetalFftError> {
        self.rec.alloc_transient(bytes)
    }

    /// Compute the liveness-interval aliasing layout for all live transient buffers in this graph.
    #[must_use]
    pub fn transient_memory_plan(&self) -> TransientMemoryPlan {
        self.rec.transient_memory_plan()
    }

    /// Minimum arena size in bytes needed for all live transient buffers after aliasing.
    #[must_use]
    pub fn peak_transient_bytes(&self) -> usize {
        self.rec.transient_memory_plan().peak_bytes()
    }

    /// Sum of aligned byte sizes of all live transient buffers without aliasing.
    #[must_use]
    pub fn unaliased_transient_bytes(&self) -> usize {
        self.rec.transient_memory_plan().unaliased_bytes()
    }

    /// Discard all recorded compute passes and transient declarations, retaining pass storage.
    pub fn clear(&mut self) {
        self.rec.clear();
    }

    /// Prepare all recorded compute passes for synchronous or asynchronous [`MetalFlight`]
    /// submission without a transient arena (`peak_transient_bytes() == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if the graph uses live transient buffers (use
    /// [`Self::prepare_with_workspace`] or [`Self::prepare_with_arena`] instead).
    pub fn prepare<'a>(&'a self) -> Result<PreparedMetalGraph<'a>, MetalFftError>
    where
        'b: 'a,
    {
        let inner = self.rec.prepare_with_arena(self.ctx, None)?;
        Ok(PreparedMetalGraph { inner })
    }

    /// Prepare all recorded compute passes for synchronous or asynchronous [`MetalFlight`]
    /// submission, backing live transient buffers with a pooled arena inside `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if arena allocation fails, or [`MetalFftError::Fft`] if
    /// a transient buffer offset overflows `usize`.
    pub fn prepare_with_workspace<'a>(
        &'a self,
        workspace: &'a mut MetalWorkspace,
    ) -> Result<PreparedMetalGraph<'a>, MetalFftError>
    where
        'b: 'a,
    {
        if !self.rec.has_transients() {
            let inner = self.rec.prepare_with_arena(self.ctx, None)?;
            return Ok(PreparedMetalGraph { inner });
        }

        let plan = self.rec.transient_memory_plan();
        let arena = if plan.peak_bytes() > 0 {
            Some(&*workspace.ensure_scratch(plan.peak_bytes())?)
        } else {
            None
        };

        let inner = self
            .rec
            .prepare_with_arena_and_plan(self.ctx, arena, Some(&plan))?;
        Ok(PreparedMetalGraph { inner })
    }

    /// Prepare all recorded compute passes for synchronous or asynchronous [`MetalFlight`]
    /// submission, backing live transient buffers with caller-provided `arena`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if `arena` is smaller than [`Self::peak_transient_bytes`],
    /// or [`MetalFftError::Fft`] if a transient buffer offset overflows `usize`.
    pub fn prepare_with_arena<'a>(
        &'a self,
        arena: &'a SharedMetalBuffer,
    ) -> Result<PreparedMetalGraph<'a>, MetalFftError>
    where
        'b: 'a,
    {
        let inner = self.rec.prepare_with_arena(self.ctx, Some(arena))?;
        Ok(PreparedMetalGraph { inner })
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer` and wait for completion,
    /// returning hardware GPU and host wall-clock timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if the graph uses live transient buffers or if Metal
    /// command-buffer submission or execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_timed(&self) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.rec.execute_with_arena_timed(self.ctx, None) }
    }

    /// Submit all recorded compute passes using `workspace` for transient arena backing and return
    /// hardware GPU and host wall-clock timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if transient arena allocation or Metal command-buffer
    /// execution fails, or [`MetalFftError::Fft`] if a transient buffer offset overflows `usize`.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any external bound buffer during
    /// GPU execution.
    pub unsafe fn execute_with_workspace_timed(
        &self,
        workspace: &mut MetalWorkspace,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        let queue_kind = workspace.queue_kind();

        if !self.rec.has_transients() {
            // SAFETY: Upheld by caller.
            let receipt = match queue_kind {
                Some(kind) => unsafe {
                    self.rec
                        .execute_with_arena_on_queue_and_plan(self.ctx, None, None, kind)?
                },
                None => unsafe { self.rec.execute_with_arena_timed(self.ctx, None)? },
            };
            workspace.record_receipt(receipt);
            return Ok(receipt);
        }

        let plan = self.rec.transient_memory_plan();
        let arena = if plan.peak_bytes() > 0 {
            Some(&*workspace.ensure_scratch(plan.peak_bytes())?)
        } else {
            None
        };

        // SAFETY: Upheld by caller.
        let receipt = match queue_kind {
            Some(kind) => unsafe {
                self.rec
                    .execute_with_arena_on_queue_and_plan(self.ctx, arena, Some(&plan), kind)?
            },
            None => unsafe {
                self.rec
                    .execute_with_arena_timed_and_plan(self.ctx, arena, Some(&plan))?
            },
        };
        workspace.record_receipt(receipt);

        Ok(receipt)
    }

    /// Submit all recorded compute passes on an explicit dedicated Metal hardware command queue
    /// ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]) and return hardware GPU +
    /// host wall-clock timing telemetry (requires `peak_transient_bytes() == 0`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if live transient buffers are present or execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_on_queue(
        &self,
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe {
            self.rec
                .execute_with_arena_on_queue_and_plan(self.ctx, None, None, queue_kind)
        }
    }

    /// Submit all recorded compute passes using `workspace` for transient arena backing on an
    /// explicit dedicated [`MetalQueueKind`], storing the hardware timing receipt in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if arena allocation or command-buffer execution fails,
    /// or [`MetalFftError::Fft`] if a transient buffer offset overflows `usize`.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any external bound buffer during
    /// GPU execution.
    pub unsafe fn execute_with_workspace_on_queue(
        &self,
        workspace: &mut MetalWorkspace,
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        if !self.rec.has_transients() {
            // SAFETY: Upheld by caller.
            let receipt = unsafe {
                self.rec
                    .execute_with_arena_on_queue_and_plan(self.ctx, None, None, queue_kind)?
            };
            workspace.record_receipt(receipt);
            return Ok(receipt);
        }

        let plan = self.rec.transient_memory_plan();
        let arena = if plan.peak_bytes() > 0 {
            Some(&*workspace.ensure_scratch(plan.peak_bytes())?)
        } else {
            None
        };

        // SAFETY: Upheld by caller.
        let receipt = unsafe {
            self.rec.execute_with_arena_on_queue_and_plan(
                self.ctx,
                arena,
                Some(&plan),
                queue_kind,
            )?
        };
        workspace.record_receipt(receipt);

        Ok(receipt)
    }

    /// Prepare this graph and replay all recorded passes `iterations` consecutive times separated
    /// by GPU compute memory barriers inside a single `MTLCommandBuffer`
    /// (`MetalComputeGraph::execute_repeat`), returning hardware GPU timing telemetry.
    ///
    /// Requires `peak_transient_bytes() == 0`; use [`Self::execute_repeat_with_workspace`] when
    /// transient buffers are present.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if live transients are present or execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_repeat(
        &self,
        iterations: usize,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        let prepared = self.prepare()?;

        // SAFETY: Upheld by caller.
        unsafe { prepared.execute_repeat(iterations) }
    }

    /// Prepare this graph with `workspace` transient arena backing and replay all recorded passes
    /// `iterations` consecutive times inside a single `MTLCommandBuffer`, honoring
    /// [`MetalWorkspace::queue_kind`] when set and storing the hardware receipt in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if arena allocation, preparation, or execution fails,
    /// or [`MetalFftError::Fft`] on transient offset overflow.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any external bound buffer during
    /// GPU execution.
    pub unsafe fn execute_repeat_with_workspace(
        &self,
        iterations: usize,
        workspace: &mut MetalWorkspace,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        let queue_kind = workspace.queue_kind();

        let receipt = {
            let prepared = self.prepare_with_workspace(workspace)?;

            // SAFETY: Upheld by caller.
            match queue_kind {
                Some(kind) => unsafe {
                    prepared
                        .execute_repeat_with_priority(iterations, queue_kind_to_priority(kind))?
                },
                None => unsafe { prepared.execute_repeat(iterations)? },
            }
        };

        workspace.record_receipt(receipt);
        Ok(receipt)
    }

    /// Submit all recorded compute passes using caller-provided `arena` for transient backing and
    /// return hardware GPU and host wall-clock timing telemetry.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if `arena` is smaller than [`Self::peak_transient_bytes`]
    /// or Metal command-buffer execution fails, or [`MetalFftError::Fft`] if a transient buffer
    /// offset overflows `usize`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `arena` does not alias any external bound buffer and no CPU thread
    /// concurrently accesses `arena` or any external buffer during GPU execution.
    pub unsafe fn execute_with_arena_timed(
        &self,
        arena: &SharedMetalBuffer,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.rec.execute_with_arena_timed(self.ctx, Some(arena)) }
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer` and wait for completion.
    ///
    /// Requires that the graph uses no live transient buffers (`peak_transient_bytes() == 0`);
    /// otherwise call [`Self::execute_with_workspace`] or [`Self::execute_with_arena`].
    ///
    /// The recorded passes are preserved after execution so the graph may be replayed; use
    /// [`Self::execute_and_clear`] for one-shot graphs.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if the graph uses live transient buffers (requiring
    /// [`Self::execute_with_workspace`] or [`Self::execute_with_arena`]) or if Metal
    /// command-buffer submission or execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any
    /// [`SharedMetalBuffer`] bound into this graph while GPU execution is in progress.
    pub unsafe fn execute(&self) -> Result<(), MetalFftError> {
        // SAFETY: Buffer sizes and per-pass aliasing invariants were checked during `encode_*`;
        // exclusive CPU/GPU synchronization is upheld by the caller.
        unsafe { self.rec.execute_with_arena(self.ctx, None) }
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer`, wait for completion,
    /// and clear all recorded passes on success.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if the graph uses live transient buffers (requiring
    /// [`Self::execute_with_workspace_and_clear`] or [`Self::execute_with_arena`]) or if Metal
    /// command-buffer submission or execution fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any
    /// [`SharedMetalBuffer`] bound into this graph while GPU execution is in progress.
    pub unsafe fn execute_and_clear(&mut self) -> Result<(), MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.execute()? };
        self.clear();

        Ok(())
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer`, backing all live
    /// transient buffers with a single aliased arena pooled inside `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if transient arena allocation or Metal command-buffer
    /// execution fails, or [`MetalFftError::Fft`] if a transient buffer offset overflows `usize`.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any external
    /// [`SharedMetalBuffer`] bound into this graph while GPU execution is in progress.
    pub unsafe fn execute_with_workspace(
        &self,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !self.rec.has_transients() {
            // SAFETY: Upheld by caller.
            return unsafe { self.rec.execute_with_arena(self.ctx, None) };
        }

        let plan = self.rec.transient_memory_plan();
        let arena = if plan.peak_bytes() > 0 {
            Some(&*workspace.ensure_scratch(plan.peak_bytes())?)
        } else {
            None
        };

        // SAFETY: `arena` is exclusively borrowed via `workspace` for the duration of this call,
        // and caller upholds exclusive access to all external `SharedMetalBuffer` bindings.
        unsafe {
            self.rec
                .execute_with_arena_and_plan(self.ctx, arena, Some(&plan))
        }
    }

    /// Submit all recorded compute passes using `workspace` for transient arena backing, wait for
    /// completion, and clear the graph on success.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if transient arena allocation or Metal command-buffer
    /// execution fails, or [`MetalFftError::Fft`] if a transient buffer offset overflows `usize`.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads from or writes to any external
    /// [`SharedMetalBuffer`] bound into this graph while GPU execution is in progress.
    pub unsafe fn execute_with_workspace_and_clear(
        &mut self,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.execute_with_workspace(workspace)? };
        self.clear();

        Ok(())
    }

    /// Submit all recorded compute passes in a single `MTLCommandBuffer`, backing all live
    /// transient buffers with caller-provided `arena` (must hold at least
    /// [`Self::peak_transient_bytes`] bytes and be distinct from all external IO buffers).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Metal`] if `arena` is smaller than [`Self::peak_transient_bytes`]
    /// or Metal command-buffer execution fails, or [`MetalFftError::Fft`] if a transient buffer
    /// offset overflows `usize`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `arena` does not alias any external [`SharedMetalBuffer`] bound into
    /// this graph, and no CPU thread concurrently accesses `arena` or any external buffer during
    /// GPU execution.
    pub unsafe fn execute_with_arena(
        &self,
        arena: &SharedMetalBuffer,
    ) -> Result<(), MetalFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.rec.execute_with_arena(self.ctx, Some(arena)) }
    }

    #[inline]
    pub(crate) fn validate_buffer(&self, buf: GraphBuffer<'b>) -> Result<(), MetalFftError> {
        self.rec.validate_buffer(buf)
    }

    pub(crate) fn resolve_scratch(
        &mut self,
        scratch: GraphScratch<'b>,
        need_bytes: usize,
        distinct_from: &[GraphBuffer<'b>],
        label: &str,
    ) -> Result<Option<GraphBuffer<'b>>, MetalFftError> {
        for &buf in distinct_from {
            self.rec.validate_buffer(buf)?;
        }

        if need_bytes == 0 {
            if let GraphScratch::Buffer(b) = scratch {
                self.rec.validate_buffer(b)?;
            }

            return Ok(None);
        }

        match scratch {
            GraphScratch::Auto => {
                let t = self.rec.alloc_transient(need_bytes)?;
                Ok(Some(GraphBuffer::Transient(t)))
            }
            GraphScratch::Buffer(b) => {
                self.rec.validate_buffer(b)?;

                if distinct_from.iter().any(|&other| other.same_backing(b)) {
                    return Err(MetalError::InvalidArgument {
                        message: format!("{label} scratch buffer must be distinct from IO buffers"),
                    }
                    .into());
                }

                if b.logical_bytes() < need_bytes {
                    return Err(MetalError::InvalidArgument {
                        message: format!("SharedMetalBuffer too small for {label} scratch"),
                    }
                    .into());
                }

                Ok(Some(b))
            }
            GraphScratch::None => Err(MetalError::InvalidArgument {
                message: format!("{label} requires a scratch SharedMetalBuffer"),
            }
            .into()),
        }
    }

    #[inline]
    pub(crate) fn recorder_mut(&mut self) -> &mut PassRecorder<'b> {
        &mut self.rec
    }

    /// Record a GPU pass extracting the real component `Re(src[i])` from `count` complex elements
    /// into `dst` (enabling zero-copy chaining from complex channelizer/CZT/NUFFT outputs into
    /// real-input [`MetalWelchPlan`] or [`MetalStftPlan`] passes in the same graph).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on overflow, [`MetalFftError::ExceedsGpuLimit`] if `count`
    /// exceeds `u32::MAX`, or [`MetalFftError::Metal`] if buffers are undersized or invalid.
    pub fn encode_complex_to_real<S: MetalScalar>(
        &mut self,
        src: impl Into<GraphBuffer<'b>>,
        dst: impl Into<GraphBuffer<'b>>,
        count: usize,
    ) -> Result<(), MetalFftError> {
        if count == 0 {
            return Ok(());
        }

        let src_buf = src.into();
        let dst_buf = dst.into();
        self.validate_buffer(src_buf)?;
        self.validate_buffer(dst_buf)?;

        let need_src = count
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_dst = count
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if src_buf.logical_bytes() < need_src || dst_buf.logical_bytes() < need_dst {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for encode_complex_to_real".into(),
            }
            .into());
        }

        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let count_u32 = to_u32(count)?;

        self.rec.push_1d(
            S::pipe_complex_to_real(kernels),
            &[
                PassBufferBinding::new(0, src_buf),
                PassBufferBinding::new(1, dst_buf),
            ],
            2,
            ParamBox::Rfft(RfftParams {
                n: count_u32,
                half: 0,
                spec_len: 0,
                batch: 1,
                scale: 1.0,
                scale_lo: 0.0,
                _pad1: 0,
                _pad2: 0,
            }),
            count,
        );

        Ok(())
    }

    /// Composable graph helper delegating to [`MetalWelchPlan::encode_psd_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalWelchPlan::encode_psd_shared`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_welch<S: MetalScalar>(
        &mut self,
        plan: &'b MetalWelchPlan<S>,
        signal: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        signal_len: usize,
        batch: usize,
        sample_rate_hz: S,
        density: bool,
    ) -> Result<(), MetalFftError> {
        plan.encode_psd_shared(
            signal,
            output,
            scratch,
            signal_len,
            batch,
            sample_rate_hz,
            density,
            self,
        )
    }

    /// Composable graph helper delegating to [`MetalStftPlan::encode_stft_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalStftPlan::encode_stft_shared`].
    pub fn encode_stft<S: MetalScalar>(
        &mut self,
        plan: &'b MetalStftPlan<S>,
        signal: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        signal_len: usize,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        plan.encode_stft_shared(signal, output, scratch, signal_len, batch, self)
    }

    /// Composable graph helper delegating to [`MetalConvolver::encode_convolve_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalConvolver::encode_convolve_shared`].
    pub fn encode_convolve<S: MetalScalar>(
        &mut self,
        plan: &'b MetalConvolver<S>,
        padded_io: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        plan.encode_convolve_shared(padded_io, scratch, batch, self)
    }

    /// Composable graph helper delegating to [`MetalCztPlan::encode_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalCztPlan::encode_shared`].
    pub fn encode_czt<S: MetalScalar>(
        &mut self,
        plan: &'b MetalCztPlan<S>,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        plan.encode_shared(input, output, scratch, batch, self)
    }

    /// Composable graph helper delegating to [`MetalCztPlan::encode_real_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalCztPlan::encode_real_shared`].
    pub fn encode_czt_real<S: MetalScalar>(
        &mut self,
        plan: &'b MetalCztPlan<S>,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        plan.encode_real_shared(input, output, scratch, batch, self)
    }

    /// Composable graph helper delegating to [`MetalChannelizer::encode_analyze_shared`]
    /// (frame-major) or [`MetalChannelizer::encode_analyze_channel_major_shared`] when
    /// `channel_major` is `true`.
    ///
    /// # Errors
    ///
    /// See [`MetalChannelizer::encode_analyze_shared`].
    pub fn encode_channelize<S: MetalScalar>(
        &mut self,
        plan: &'b MetalChannelizer<S>,
        input: impl Into<GraphBuffer<'b>>,
        output: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        num_frames: usize,
        channel_major: bool,
    ) -> Result<(), MetalFftError> {
        if channel_major {
            plan.encode_analyze_channel_major_shared(input, output, scratch, num_frames, self)
        } else {
            plan.encode_analyze_shared(input, output, scratch, num_frames, self)
        }
    }

    /// Composable graph helper delegating to [`MetalNufftPlan1D::encode_type1_batched_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalNufftPlan1D::encode_type1_batched_shared`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_nufft_type1<S: MetalScalar>(
        &mut self,
        plan: &'b MetalNufftPlan1D<S>,
        x: impl Into<GraphBuffer<'b>>,
        strengths: impl Into<GraphBuffer<'b>>,
        modes_out: impl Into<GraphBuffer<'b>>,
        num_points: usize,
        batch: usize,
        direction: Direction,
    ) -> Result<(), MetalFftError> {
        plan.encode_type1_batched_shared(
            x, strengths, modes_out, num_points, batch, direction, self,
        )
    }

    /// Composable graph helper delegating to [`MetalNufftPlan1D::encode_type2_batched_shared`].
    ///
    /// # Errors
    ///
    /// See [`MetalNufftPlan1D::encode_type2_batched_shared`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_nufft_type2<S: MetalScalar>(
        &mut self,
        plan: &'b MetalNufftPlan1D<S>,
        x: impl Into<GraphBuffer<'b>>,
        modes: impl Into<GraphBuffer<'b>>,
        out: impl Into<GraphBuffer<'b>>,
        num_points: usize,
        batch: usize,
        direction: Direction,
    ) -> Result<(), MetalFftError> {
        plan.encode_type2_batched_shared(x, modes, out, num_points, batch, direction, self)
    }
}

/// Internal recursive unroll helper for [`double_buffer_metal_stream!`] overlapping CPU staging
/// of one slot with live asynchronous GPU execution (`MetalFlight`) of the other slot over an
/// 8-chunk window without code duplication or unsafe lifetime casts.
macro_rules! double_buffer_metal_step {
    (
        @tail
        prev_flight = $prev_f:ident,
        prev_prep = $prev_p:ident,
        prev_graph = $prev_g:ident,
        prev_slot = $prev_slot:ident,
        prev_idx = $prev_idx:expr,
        download = |$dl_slot:ident, $dl_idx:ident| $download_body:block
    ) => {{
        $prev_f.wait()?;
        drop($prev_p);
        drop($prev_g);

        {
            let $dl_slot = &mut $prev_slot;
            let $dl_idx = $prev_idx;
            $download_body
        }
    }};

    (
        ctx = $ctx:expr,
        total = $total:expr,
        idx = $idx:expr,
        prev_flight = $prev_f:ident,
        prev_prep = $prev_p:ident,
        prev_graph = $prev_g:ident,
        prev_slot = $prev_slot:ident,
        prev_idx = $prev_idx:expr,
        cur_slot = $cur_slot:ident,
        upload = |$up_slot:ident, $up_idx:ident| $upload_body:block,
        encode = |$enc_slot:ident, $enc_idx:ident, $enc_graph:ident| $encode_body:block,
        download = |$dl_slot:ident, $dl_idx:ident| $download_body:block,
        rem = []
    ) => {{
        if $idx >= $total {
            crate::graph::double_buffer_metal_step!(
                @tail
                prev_flight = $prev_f,
                prev_prep = $prev_p,
                prev_graph = $prev_g,
                prev_slot = $prev_slot,
                prev_idx = $prev_idx,
                download = |$dl_slot, $dl_idx| $download_body
            );
        } else {
            let __cur_idx = $idx;
            {
                let $up_slot = &mut $cur_slot;
                let $up_idx = __cur_idx;
                $upload_body
            }

            let mut __cur_g = crate::graph::MetalFftGraph::with_context($ctx);
            {
                let $enc_slot = &$cur_slot;
                let $enc_idx = __cur_idx;
                let $enc_graph = &mut __cur_g;
                $encode_body
            }
            let __cur_p = __cur_g.prepare()?;
            // SAFETY: `$cur_slot` is disjoint from `$prev_slot` and remains borrowed by `__cur_f`.
            let __cur_f = unsafe { __cur_p.submit_async()? };

            crate::graph::double_buffer_metal_step!(
                @tail
                prev_flight = $prev_f,
                prev_prep = $prev_p,
                prev_graph = $prev_g,
                prev_slot = $prev_slot,
                prev_idx = $prev_idx,
                download = |$dl_slot, $dl_idx| $download_body
            );

            crate::graph::double_buffer_metal_step!(
                @tail
                prev_flight = __cur_f,
                prev_prep = __cur_p,
                prev_graph = __cur_g,
                prev_slot = $cur_slot,
                prev_idx = __cur_idx,
                download = |$dl_slot, $dl_idx| $download_body
            );
        }
    }};

    (
        ctx = $ctx:expr,
        total = $total:expr,
        idx = $idx:expr,
        prev_flight = $prev_f:ident,
        prev_prep = $prev_p:ident,
        prev_graph = $prev_g:ident,
        prev_slot = $prev_slot:ident,
        prev_idx = $prev_idx:expr,
        cur_slot = $cur_slot:ident,
        upload = |$up_slot:ident, $up_idx:ident| $upload_body:block,
        encode = |$enc_slot:ident, $enc_idx:ident, $enc_graph:ident| $encode_body:block,
        download = |$dl_slot:ident, $dl_idx:ident| $download_body:block,
        rem = [$head:tt $($rest:tt)*]
    ) => {{
        if $idx >= $total {
            crate::graph::double_buffer_metal_step!(
                @tail
                prev_flight = $prev_f,
                prev_prep = $prev_p,
                prev_graph = $prev_g,
                prev_slot = $prev_slot,
                prev_idx = $prev_idx,
                download = |$dl_slot, $dl_idx| $download_body
            );
        } else {
            let __cur_idx = $idx;
            {
                let $up_slot = &mut $cur_slot;
                let $up_idx = __cur_idx;
                $upload_body
            }

            let mut __cur_g = crate::graph::MetalFftGraph::with_context($ctx);
            {
                let $enc_slot = &$cur_slot;
                let $enc_idx = __cur_idx;
                let $enc_graph = &mut __cur_g;
                $encode_body
            }
            let __cur_p = __cur_g.prepare()?;
            // SAFETY: `$cur_slot` is disjoint from `$prev_slot` and remains borrowed by `__cur_f`.
            let __cur_f = unsafe { __cur_p.submit_async()? };

            crate::graph::double_buffer_metal_step!(
                @tail
                prev_flight = $prev_f,
                prev_prep = $prev_p,
                prev_graph = $prev_g,
                prev_slot = $prev_slot,
                prev_idx = $prev_idx,
                download = |$dl_slot, $dl_idx| $download_body
            );

            crate::graph::double_buffer_metal_step!(
                ctx = $ctx,
                total = $total,
                idx = __cur_idx + 1,
                prev_flight = __cur_f,
                prev_prep = __cur_p,
                prev_graph = __cur_g,
                prev_slot = $cur_slot,
                prev_idx = __cur_idx,
                cur_slot = $prev_slot,
                upload = |$up_slot, $up_idx| $upload_body,
                encode = |$enc_slot, $enc_idx, $enc_graph| $encode_body,
                download = |$dl_slot, $dl_idx| $download_body,
                rem = [$($rest)*]
            );
        }
    }};
}

/// Internal double-buffered 16-chunk-window pipelined `MetalFlight` streaming driver over two
/// disjoint Unified-Memory buffer slots (`$slot0` and `$slot1`).
///
/// Overlaps CPU staging (`upload` + `download`) of one slot with live asynchronous GPU execution
/// (`MetalFlight`) of the other slot across 16 consecutive chunks per pipeline window with zero
/// unsafe lifetime casts and drop-safe error handling.
macro_rules! double_buffer_metal_stream {
    (
        ctx = $ctx:expr,
        count = $count:expr,
        slot0 = $slot0:ident,
        slot1 = $slot1:ident,
        upload = |$up_slot:ident, $up_idx:ident| $upload_body:block,
        encode = |$enc_slot:ident, $enc_idx:ident, $enc_graph:ident| $encode_body:block,
        download = |$dl_slot:ident, $dl_idx:ident| $download_body:block $(,)?
    ) => {{
        let __total: usize = $count;
        let mut __base: usize = 0;

        while __base < __total {
            let __i0 = __base;

            {
                let $up_slot = &mut $slot0;
                let $up_idx = __i0;
                $upload_body
            }

            let mut __g0 = crate::graph::MetalFftGraph::with_context($ctx);
            {
                let $enc_slot = &$slot0;
                let $enc_idx = __i0;
                let $enc_graph = &mut __g0;
                $encode_body
            }
            let __p0 = __g0.prepare()?;
            // SAFETY: `$slot0` is exclusively owned by this stream and remains borrowed by `__f0`.
            let __f0 = unsafe { __p0.submit_async()? };

            crate::graph::double_buffer_metal_step!(
                ctx = $ctx,
                total = __total,
                idx = __i0 + 1,
                prev_flight = __f0,
                prev_prep = __p0,
                prev_graph = __g0,
                prev_slot = $slot0,
                prev_idx = __i0,
                cur_slot = $slot1,
                upload = |$up_slot, $up_idx| $upload_body,
                encode = |$enc_slot, $enc_idx, $enc_graph| $encode_body,
                download = |$dl_slot, $dl_idx| $download_body,
                rem = [_ _ _ _ _ _ _ _ _ _ _ _ _ _]
            );

            __base += 16;
        }
    }};
}

pub(crate) use double_buffer_metal_step;
pub(crate) use double_buffer_metal_stream;
