//! Compute-pass recording, transient interval aliasing, hardware ICB preparation, and dispatch.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};

use cauldrun_metal::{
    MetalBufferBinding, MetalBytesBinding, MetalComputeGraph, MetalContext, MetalDispatchReceipt,
    MetalDispatchSpec, MetalError, MetalFlight, MetalPipeline, MetalQueueKind, MtlSize,
    SharedMetalBuffer,
};
use cauldrun_scheduler::JobPriority;
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, TransientAllocation, TransientBuffer, TransientMemoryPlan};
use crate::msl::TransposeParams;

use super::params::{
    InlineBindings, ParamBox, PassBufferBinding, SUB_BUFFER_ALIGN, checked_align_up, to_u32,
};

#[derive(Clone, Copy, Debug)]
struct TransientSlot {
    byte_len: usize,
    aligned_bytes: usize,
    live: Option<(usize, usize)>,
}

static NEXT_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

struct RecordedPass<'b> {
    pipeline: &'static MetalPipeline,
    buffers: InlineBindings<'b>,
    param_index: usize,
    param: ParamBox,
    tg_mem: [(usize, usize); 1],
    tg_mem_len: usize,
    dispatch_by_tg: bool,
    grid: MtlSize,
    threadgroup: MtlSize,
}

const INLINE_PASS_CAP: usize = 16;

/// Stack-inline pass list avoiding heap allocation for single-shot recorders up to 16 passes,
/// spilling transparently to `Vec` for larger multi-pass graphs.
#[allow(clippy::large_enum_variant)]
enum PassStorage<'b> {
    Inline {
        data: [MaybeUninit<RecordedPass<'b>>; INLINE_PASS_CAP],
        len: usize,
    },
    Heap(Vec<RecordedPass<'b>>),
}

impl<'b> PassStorage<'b> {
    #[inline]
    fn new() -> Self {
        const {
            assert!(!std::mem::needs_drop::<RecordedPass<'_>>());
        }

        Self::Inline {
            data: [const { MaybeUninit::uninit() }; INLINE_PASS_CAP],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[RecordedPass<'b>] {
        match self {
            Self::Inline { data, len } => {
                // SAFETY: Indices `0..*len` are initialized and `RecordedPass` has no `Drop` glue.
                unsafe {
                    std::slice::from_raw_parts(data.as_ptr().cast::<RecordedPass<'b>>(), *len)
                }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn push(&mut self, pass: RecordedPass<'b>) {
        match self {
            Self::Inline { data, len } => {
                if *len < INLINE_PASS_CAP {
                    data[*len].write(pass);
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(INLINE_PASS_CAP * 2);
                    for slot in data.iter() {
                        // SAFETY: All `INLINE_PASS_CAP` entries are initialized; `RecordedPass`
                        // has no `Drop` glue, so bitwise move is sound.
                        v.push(unsafe { slot.assume_init_read() });
                    }
                    v.push(pass);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(pass),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }
}

impl<'b> std::ops::Deref for PassStorage<'b> {
    type Target = [RecordedPass<'b>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

const INLINE_SPEC_CAP: usize = 16;
const INLINE_BUF_CAP: usize = 64;

#[inline]
fn param_bytes<'p>(pass: &'p RecordedPass<'_>) -> MetalBytesBinding<'p> {
    match &pass.param {
        ParamBox::TgRadix2(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::TgRadix2Ds(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::TgRadix2Batched(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::TgHighRadix(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::TgMixed(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Stockham(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::FourStepTwiddle(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::ScaleCopy(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Bluestein(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Rfft(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Transpose(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Dct(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::CmulBroadcast(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::StftFrame(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::WelchAccum(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Torus(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Nufft(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::NufftScan(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Channelizer(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Apft(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Conv1dTg(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Conv2dOls(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Conv3dOls(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::ZeroFill(p) => MetalBytesBinding::from_pod(pass.param_index, p),
        ParamBox::Bf16Convert(p) => MetalBytesBinding::from_pod(pass.param_index, p),
    }
}

/// Pack every recorded pass's `ParamBox` into one 256-byte-aligned uniform `SharedMetalBuffer`
/// slab so `MetalComputeGraph` can bind all parameters via `MetalBufferBinding::with_offset`
/// (zero `setBytes`) and compile directly into a hardware `MTLIndirectCommandBuffer`.
fn pack_param_slab(
    ctx: &'static MetalContext,
    passes: &[RecordedPass<'_>],
) -> Result<SharedMetalBuffer, MetalFftError> {
    let total_bytes = passes
        .len()
        .checked_mul(SUB_BUFFER_ALIGN)
        .ok_or(FftError::SizeOverflow)?;
    let mut slab = ctx.alloc_shared_bytes(total_bytes.max(SUB_BUFFER_ALIGN))?;
    let dst = slab.as_mut_slice::<u8>(total_bytes);

    for (i, pass) in passes.iter().enumerate() {
        let bytes = pass.param.as_bytes();
        let off = i * SUB_BUFFER_ALIGN;
        dst[off..off + bytes.len()].copy_from_slice(bytes);
    }

    Ok(slab)
}

/// Resolved pass descriptors backed by a single 256B-aligned uniform parameter slab and a
/// pre-encoded [`MetalComputeGraph`] (`MTLIndirectCommandBuffer` on Apple Silicon Metal),
/// ready for zero-allocation synchronous replay or asynchronous [`MetalFlight`] submission.
pub(crate) struct PreparedPasses<'a> {
    /// Declared FIRST so it drops before `_resolved_buffers`, `_tg_mems`, and `_param_slab`.
    compute_graph: Option<MetalComputeGraph<'a>>,
    _resolved_buffers: Box<[MetalBufferBinding<'a>]>,
    _tg_mems: Box<[[(usize, usize); 1]]>,
    _param_slab: Option<Box<SharedMetalBuffer>>,
    ctx: &'static MetalContext,
    pass_count: usize,
}

impl<'a> PreparedPasses<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        self.pass_count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pass_count == 0
    }

    /// Returns `true` when this prepared pass chain replays through a hardware
    /// `MTLIndirectCommandBuffer`.
    #[inline]
    pub fn uses_indirect_command_buffer(&self) -> bool {
        self.compute_graph
            .as_ref()
            .is_some_and(MetalComputeGraph::uses_indirect_command_buffer)
    }

    /// Erase the external borrow lifetime `'a` into `'static` for storage inside a plan's
    /// [`super::PlanIcbCache`].
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// 1. The owning [`super::PlanIcbCache`] is declared FIRST in its owning plan struct and drops
    ///    before any plan-owned constant buffer bound into these passes.
    /// 2. Every plan-owned constant buffer AND every cache-owned staging/scratch buffer bound
    ///    into these passes is heap-pinned (`Box<SharedMetalBuffer>`) and strictly outlives
    ///    this [`PreparedPasses<'static>`].
    pub(super) unsafe fn into_cached_static(self) -> PreparedPasses<'static> {
        // SAFETY: `PreparedPasses<'a>` and `PreparedPasses<'static>` have identical layout;
        // caller upholds the lifetime invariants documented above.
        unsafe { std::mem::transmute::<PreparedPasses<'a>, PreparedPasses<'static>>(self) }
    }

    /// Submit all prepared passes asynchronously via the pre-encoded ICB, returning a
    /// [`MetalFlight`] tied to `&self`.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently reads or writes any buffer bound into these
    /// passes while the returned [`MetalFlight`] is active.
    pub unsafe fn submit_async(&self) -> Result<MetalFlight<'_>, MetalFftError> {
        match &self.compute_graph {
            Some(graph) => Ok(graph.launch_async()?),
            None => {
                // SAFETY: 0 passes touch no buffers.
                let flight = unsafe { self.ctx.dispatch_batch_async(&[])? };
                Ok(flight)
            }
        }
    }

    /// Execute all prepared passes synchronously (via pre-encoded ICB replay when supported).
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute(&self) -> Result<(), MetalFftError> {
        if let Some(ref graph) = self.compute_graph {
            let _ = graph.launch_timed()?;
        }

        Ok(())
    }

    /// Execute all prepared passes synchronously and return hardware GPU + wall-clock timing.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_timed(&self) -> Result<MetalDispatchReceipt, MetalFftError> {
        match &self.compute_graph {
            Some(graph) => Ok(graph.launch_timed()?),
            None => Ok(MetalDispatchReceipt::default()),
        }
    }

    /// Execute all prepared passes synchronously on an explicit dedicated hardware command queue
    /// ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]) and return timing telemetry.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_on_queue(
        &self,
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        let priority = queue_kind_to_priority(queue_kind);

        // SAFETY: Upheld by caller.
        unsafe { self.execute_repeat_with_priority(1, priority) }
    }

    /// Execute `iterations` consecutive replays of this prepared graph separated by GPU compute
    /// memory barriers inside a single `MTLCommandBuffer` and single compute command encoder
    /// (zero mid-loop CPU submits).
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_repeat(
        &self,
        iterations: usize,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        match &self.compute_graph {
            Some(graph) => Ok(graph.execute_repeat(iterations)?),
            None => Ok(MetalDispatchReceipt::default()),
        }
    }

    /// Execute `iterations` consecutive replays of this prepared graph inside a single
    /// `MTLCommandBuffer` on the dedicated hardware queue selected by `priority`.
    ///
    /// # Safety
    ///
    /// Caller must ensure no CPU thread concurrently accesses any bound buffer during execution.
    pub unsafe fn execute_repeat_with_priority(
        &self,
        iterations: usize,
        priority: JobPriority,
    ) -> Result<MetalDispatchReceipt, MetalFftError> {
        match &self.compute_graph {
            Some(graph) => Ok(graph.execute_repeat_with_priority(iterations, priority)?),
            None => Ok(MetalDispatchReceipt::default()),
        }
    }
}

#[inline]
pub(crate) const fn queue_kind_to_priority(queue_kind: MetalQueueKind) -> JobPriority {
    match queue_kind {
        MetalQueueKind::Interactive => JobPriority::Interactive,
        MetalQueueKind::Batch => JobPriority::Batch,
        _ => JobPriority::Batch,
    }
}

/// Collects compute passes across 1D/RFFT/2D/4-step/Bluestein stages for single-`MTLCommandBuffer` dispatch.
pub(crate) struct PassRecorder<'b> {
    graph_id: u64,
    passes: PassStorage<'b>,
    transients: Vec<TransientSlot>,
}

impl<'b> PassRecorder<'b> {
    pub fn new() -> Self {
        Self {
            graph_id: NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed),
            passes: PassStorage::new(),
            transients: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.passes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.passes.is_empty()
    }

    #[inline]
    pub fn has_transients(&self) -> bool {
        !self.transients.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.passes.clear();
        self.transients.clear();
        self.graph_id = NEXT_GRAPH_ID.fetch_add(1, Ordering::Relaxed);
    }

    pub fn alloc_transient(&mut self, bytes: usize) -> Result<TransientBuffer, MetalFftError> {
        let id = to_u32(self.transients.len())?;
        let aligned_bytes = if bytes == 0 {
            0
        } else {
            checked_align_up(bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        };

        self.transients.push(TransientSlot {
            byte_len: bytes,
            aligned_bytes,
            live: None,
        });

        Ok(TransientBuffer {
            graph_id: self.graph_id,
            id,
            byte_len: bytes,
        })
    }

    pub fn validate_buffer(&self, buf: GraphBuffer<'b>) -> Result<(), MetalFftError> {
        if let GraphBuffer::Transient(t) = buf {
            let valid = t.graph_id == self.graph_id
                && self
                    .transients
                    .get(t.id as usize)
                    .is_some_and(|slot| slot.byte_len == t.byte_len);

            if !valid {
                return Err(MetalError::InvalidArgument {
                    message: "TransientBuffer does not belong to this MetalFftGraph".into(),
                }
                .into());
            }
        }

        Ok(())
    }

    pub(super) fn record_liveness(&mut self, pass_idx: usize, buffers: &[PassBufferBinding<'b>]) {
        for b in buffers {
            if let GraphBuffer::Transient(t) = b.buffer {
                debug_assert_eq!(t.graph_id, self.graph_id);
                let slot = &mut self.transients[t.id as usize];
                slot.live = match slot.live {
                    None => Some((pass_idx, pass_idx)),
                    Some((first, _)) => Some((first, pass_idx)),
                };
            }
        }
    }

    pub fn transient_memory_plan(&self) -> TransientMemoryPlan {
        if self.transients.is_empty() {
            return TransientMemoryPlan {
                peak_bytes: 0,
                unaliased_bytes: 0,
                allocations: Vec::new(),
            };
        }

        let mut live_items: Vec<(u32, usize, usize, usize, usize)> = self
            .transients
            .iter()
            .enumerate()
            .filter_map(|(id, slot)| {
                let (first, last) = slot.live?;
                if slot.aligned_bytes == 0 {
                    return None;
                }
                Some((id as u32, slot.byte_len, slot.aligned_bytes, first, last))
            })
            .collect();

        let unaliased_bytes: usize = live_items.iter().map(|item| item.2).sum();

        // Linear-scan first-fit interval packing ordered by (first_pass asc, size desc).
        live_items.sort_by(|a, b| {
            a.3.cmp(&b.3)
                .then_with(|| b.2.cmp(&a.2))
                .then(a.0.cmp(&b.0))
        });

        let mut allocations: Vec<TransientAllocation> = Vec::with_capacity(live_items.len());
        let mut overlaps: Vec<(usize, usize)> = Vec::new();
        let mut peak_bytes = 0usize;

        for (id, byte_len, aligned_bytes, first_pass, last_pass) in live_items {
            overlaps.clear();

            for prev in &allocations {
                if prev.last_pass >= first_pass {
                    overlaps.push((prev.offset, prev.offset + prev.aligned_bytes));
                }
            }

            overlaps.sort_unstable_by_key(|&(start, _)| start);

            let mut candidate = 0usize;
            for &(ov_start, ov_end) in &overlaps {
                if candidate + aligned_bytes <= ov_start {
                    break;
                }
                if ov_end > candidate {
                    candidate = ov_end;
                }
            }

            peak_bytes = peak_bytes.max(candidate + aligned_bytes);
            allocations.push(TransientAllocation {
                buffer: TransientBuffer {
                    graph_id: self.graph_id,
                    id,
                    byte_len,
                },
                offset: candidate,
                aligned_bytes,
                first_pass,
                last_pass,
            });
        }

        allocations.sort_unstable_by_key(|a| a.buffer.id);

        TransientMemoryPlan {
            peak_bytes,
            unaliased_bytes,
            allocations,
        }
    }

    pub fn push_1d(
        &mut self,
        pipeline: &'static MetalPipeline,
        buffers: &[PassBufferBinding<'b>],
        param_index: usize,
        param: ParamBox,
        total_threads: usize,
    ) {
        if total_threads == 0 {
            return;
        }

        let pass_idx = self.passes.len();
        self.record_liveness(pass_idx, buffers);

        let tg = pipeline.recommended_1d_threadgroup(total_threads);

        self.passes.push(RecordedPass {
            pipeline,
            buffers: InlineBindings::from_slice(buffers),
            param_index,
            param,
            tg_mem: [(0, 0)],
            tg_mem_len: 0,
            dispatch_by_tg: false,
            grid: MtlSize::new_1d(total_threads),
            threadgroup: MtlSize::new_1d(tg.max(1)),
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_threadgroups(
        &mut self,
        pipeline: &'static MetalPipeline,
        buffers: &[PassBufferBinding<'b>],
        param_index: usize,
        param: ParamBox,
        tg_mem: Option<(usize, usize)>,
        grid: MtlSize,
        threadgroup: MtlSize,
    ) {
        let pass_idx = self.passes.len();
        self.record_liveness(pass_idx, buffers);

        let (tg_arr, tg_len) = match tg_mem {
            Some(entry) => ([entry], 1),
            None => ([(0, 0)], 0),
        };

        self.passes.push(RecordedPass {
            pipeline,
            buffers: InlineBindings::from_slice(buffers),
            param_index,
            param,
            tg_mem: tg_arr,
            tg_mem_len: tg_len,
            dispatch_by_tg: true,
            grid,
            threadgroup,
        });
    }

    /// Resolve all recorded passes and transient buffer offsets against `arena`, returning a
    /// reusable [`PreparedPasses`] ready for synchronous or asynchronous [`MetalFlight`] dispatch.
    pub fn prepare_with_arena<'a>(
        &self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
    ) -> Result<PreparedPasses<'a>, MetalFftError>
    where
        'b: 'a,
    {
        self.prepare_with_arena_and_plan(ctx, arena, None)
    }

    /// Resolve all recorded passes using a precomputed [`TransientMemoryPlan`] when available,
    /// packing all uniform parameters into one 256B-aligned `SharedMetalBuffer` slab and building
    /// a replayable hardware `MTLIndirectCommandBuffer` via [`MetalComputeGraph`].
    pub fn prepare_with_arena_and_plan<'a>(
        &self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
        precomputed_plan: Option<&TransientMemoryPlan>,
    ) -> Result<PreparedPasses<'a>, MetalFftError>
    where
        'b: 'a,
    {
        if self.passes.is_empty() {
            return Ok(PreparedPasses {
                compute_graph: None,
                _resolved_buffers: Box::new([]),
                _tg_mems: Box::new([]),
                _param_slab: None,
                ctx,
                pass_count: 0,
            });
        }

        let mut offsets: Vec<usize> = Vec::new();

        if self.has_transients() {
            let owned_plan;
            let plan = match precomputed_plan {
                Some(p) => p,
                None => {
                    owned_plan = self.transient_memory_plan();
                    &owned_plan
                }
            };

            offsets.resize(self.transients.len(), 0);

            if plan.peak_bytes > 0 {
                let Some(arena_buf) = arena else {
                    return Err(MetalError::InvalidArgument {
                        message: "MetalFftGraph uses transient buffers; prepare or execute via *_with_workspace or *_with_arena".into(),
                    }
                    .into());
                };

                if arena_buf.logical_bytes() < plan.peak_bytes {
                    return Err(MetalError::InvalidArgument {
                        message: format!(
                            "transient arena too small: need {} bytes, got {}",
                            plan.peak_bytes,
                            arena_buf.logical_bytes()
                        ),
                    }
                    .into());
                }

                for alloc in &plan.allocations {
                    offsets[alloc.buffer.id as usize] = alloc.offset;
                }
            }
        }

        let param_slab = Box::new(pack_param_slab(ctx, &self.passes)?);
        let slab_ptr: *const SharedMetalBuffer = &raw const *param_slab;

        let total_bufs: usize = self
            .passes
            .iter()
            .map(|p| p.buffers.as_slice().len() + 1)
            .sum();
        let mut resolved_buffers_vec: Vec<MetalBufferBinding<'a>> = Vec::with_capacity(total_bufs);
        let mut buf_ranges: Vec<(usize, usize)> = Vec::with_capacity(self.passes.len());
        let mut tg_mems_vec: Vec<[(usize, usize); 1]> = Vec::with_capacity(self.passes.len());

        for (pass_idx, pass) in self.passes.iter().enumerate() {
            let buf_start = resolved_buffers_vec.len();

            for &b in pass.buffers.as_slice() {
                match b.buffer {
                    GraphBuffer::External(buf) => {
                        resolved_buffers_vec
                            .push(MetalBufferBinding::with_offset(b.index, buf, b.offset));
                    }
                    GraphBuffer::Transient(t) => {
                        let arena_buf = arena.expect("validated arena when peak_bytes > 0");
                        let base = offsets[t.id as usize];
                        let total_off = base.checked_add(b.offset).ok_or(FftError::SizeOverflow)?;
                        resolved_buffers_vec.push(MetalBufferBinding::with_offset(
                            b.index, arena_buf, total_off,
                        ));
                    }
                }
            }

            // SAFETY: `param_slab` is heap-allocated in `Box<SharedMetalBuffer>` and stored
            // after `compute_graph` in `PreparedPasses` so it stays pinned and outlives it.
            let slab_ref: &'a SharedMetalBuffer = unsafe { &*slab_ptr };
            resolved_buffers_vec.push(MetalBufferBinding::with_offset(
                pass.param_index,
                slab_ref,
                pass_idx * SUB_BUFFER_ALIGN,
            ));

            buf_ranges.push((buf_start, resolved_buffers_vec.len()));
            tg_mems_vec.push(pass.tg_mem);
        }

        let resolved_buffers = resolved_buffers_vec.into_boxed_slice();
        let tg_mems = tg_mems_vec.into_boxed_slice();
        let bufs_ptr: *const MetalBufferBinding<'a> = resolved_buffers.as_ptr();
        let tg_ptr: *const [(usize, usize); 1] = tg_mems.as_ptr();

        let mut specs: Vec<MetalDispatchSpec<'a>> = Vec::with_capacity(self.passes.len());

        for (pass_idx, (pass, &(buf_start, buf_end))) in
            self.passes.iter().zip(buf_ranges.iter()).enumerate()
        {
            // SAFETY: `resolved_buffers` and `tg_mems` are heap-allocated `Box<[_]>` slices
            // owned by `PreparedPasses` and dropped AFTER `compute_graph`.
            let pass_bufs: &'a [MetalBufferBinding<'a>] =
                unsafe { std::slice::from_raw_parts(bufs_ptr.add(buf_start), buf_end - buf_start) };
            let pass_tg: &'a [(usize, usize)] = unsafe {
                std::slice::from_raw_parts(
                    tg_ptr.add(pass_idx).cast::<(usize, usize)>(),
                    pass.tg_mem_len,
                )
            };

            specs.push(MetalDispatchSpec {
                pipeline: pass.pipeline,
                buffers: pass_bufs,
                bytes: &[],
                threadgroup_mem: pass_tg,
                dispatch_by_threadgroups: pass.dispatch_by_tg,
                grid: pass.grid,
                threadgroup: pass.threadgroup,
                // Serialize every pass after pass 0 inside Metal concurrent ICBs.
                memory_barrier: pass_idx > 0,
            });
        }

        // SAFETY: All pipelines, buffers, and uniform-slab offsets are validated and kept alive
        // by `PreparedPasses` (with `compute_graph` dropped first).
        let compute_graph = unsafe { MetalComputeGraph::new(ctx, &specs)? };

        Ok(PreparedPasses {
            compute_graph: Some(compute_graph),
            _resolved_buffers: resolved_buffers,
            _tg_mems: tg_mems,
            _param_slab: Some(param_slab),
            ctx,
            pass_count: self.passes.len(),
        })
    }

    /// Zero-allocation stack-inline dispatch path for transient-free graphs with `<= 16` passes
    /// and `<= 64` total buffer bindings.
    fn try_with_inline_specs<R>(&self, f: impl FnOnce(&[MetalDispatchSpec<'_>]) -> R) -> Option<R> {
        const {
            assert!(!std::mem::needs_drop::<MetalBufferBinding<'_>>());
            assert!(!std::mem::needs_drop::<MetalBytesBinding<'_>>());
            assert!(!std::mem::needs_drop::<MetalDispatchSpec<'_>>());
        }

        let pass_count = self.passes.len();
        if self.has_transients() || pass_count > INLINE_SPEC_CAP {
            return None;
        }

        let total_bufs: usize = self.passes.iter().map(|p| p.buffers.as_slice().len()).sum();
        if total_bufs > INLINE_BUF_CAP {
            return None;
        }

        let mut bufs = [const { MaybeUninit::<MetalBufferBinding<'_>>::uninit() }; INLINE_BUF_CAP];
        let mut ranges = [(0usize, 0usize); INLINE_SPEC_CAP];
        let mut bytes_arr =
            [const { MaybeUninit::<[MetalBytesBinding<'_>; 1]>::uninit() }; INLINE_SPEC_CAP];
        let mut buf_len = 0usize;

        for (i, pass) in self.passes.iter().enumerate() {
            let start = buf_len;

            for &b in pass.buffers.as_slice() {
                let GraphBuffer::External(buf) = b.buffer else {
                    return None;
                };
                bufs[buf_len].write(MetalBufferBinding::with_offset(b.index, buf, b.offset));
                buf_len += 1;
            }

            ranges[i] = (start, buf_len);
            bytes_arr[i].write([param_bytes(pass)]);
        }

        // SAFETY: `0..buf_len` and `0..pass_count` are fully initialized and have no `Drop` glue.
        let resolved_bufs: &[MetalBufferBinding<'_>] = unsafe {
            std::slice::from_raw_parts(bufs.as_ptr().cast::<MetalBufferBinding<'_>>(), buf_len)
        };
        let resolved_bytes: &[[MetalBytesBinding<'_>; 1]] = unsafe {
            std::slice::from_raw_parts(
                bytes_arr.as_ptr().cast::<[MetalBytesBinding<'_>; 1]>(),
                pass_count,
            )
        };

        let mut specs = [const { MaybeUninit::<MetalDispatchSpec<'_>>::uninit() }; INLINE_SPEC_CAP];
        for (i, (pass, bytes)) in self.passes.iter().zip(resolved_bytes.iter()).enumerate() {
            let (start, end) = ranges[i];
            specs[i].write(MetalDispatchSpec {
                pipeline: pass.pipeline,
                buffers: &resolved_bufs[start..end],
                bytes,
                threadgroup_mem: &pass.tg_mem[..pass.tg_mem_len],
                dispatch_by_threadgroups: pass.dispatch_by_tg,
                grid: pass.grid,
                threadgroup: pass.threadgroup,
                memory_barrier: false,
            });
        }

        // SAFETY: `0..pass_count` are fully initialized and `MetalDispatchSpec` has no `Drop` glue.
        let spec_slice: &[MetalDispatchSpec<'_>] = unsafe {
            std::slice::from_raw_parts(specs.as_ptr().cast::<MetalDispatchSpec<'_>>(), pass_count)
        };
        Some(f(spec_slice))
    }

    /// Execute all recorded passes in one Metal command buffer (for zero-transient recorders).
    ///
    /// # Safety
    ///
    /// Caller must ensure every recorded pass binds valid in-bounds buffers and that
    /// no live CPU slices alias GPU-written buffers during execution.
    pub unsafe fn execute(&self, ctx: &'static MetalContext) -> Result<(), MetalError> {
        // SAFETY: Upheld by caller.
        match unsafe { self.execute_with_arena(ctx, None) } {
            Ok(()) => Ok(()),
            Err(MetalFftError::Metal(e)) => Err(e),
            Err(other) => Err(MetalError::InvalidArgument {
                message: other.to_string(),
            }),
        }
    }

    /// Execute all recorded passes in one Metal command buffer, resolving any live transient
    /// buffer bindings against `arena`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `arena` does not alias any external [`SharedMetalBuffer`] bound into
    /// this recorder, and no live CPU slices alias GPU-written buffers during execution.
    pub unsafe fn execute_with_arena<'a>(
        &'a self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
    ) -> Result<(), MetalFftError>
    where
        'b: 'a,
    {
        // SAFETY: Upheld by caller.
        unsafe { self.execute_with_arena_and_plan(ctx, arena, None) }
    }

    /// Execute all recorded passes using a precomputed [`TransientMemoryPlan`] when available.
    ///
    /// # Safety
    ///
    /// Same invariants as [`Self::execute_with_arena`].
    pub unsafe fn execute_with_arena_and_plan<'a>(
        &'a self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
        precomputed_plan: Option<&TransientMemoryPlan>,
    ) -> Result<(), MetalFftError>
    where
        'b: 'a,
    {
        if self.passes.is_empty() {
            return Ok(());
        }

        if let Some(res) = self.try_with_inline_specs(|specs| {
            // SAFETY: Upheld by caller.
            unsafe { ctx.execute_batch(specs) }
        }) {
            res?;
            return Ok(());
        }

        let prepared = self.prepare_with_arena_and_plan(ctx, arena, precomputed_plan)?;

        // SAFETY: Upheld by caller.
        unsafe { prepared.execute() }
    }

    /// Execute all recorded passes in one Metal command buffer and return timing telemetry.
    ///
    /// # Safety
    ///
    /// Caller must ensure `arena` does not alias any external [`SharedMetalBuffer`] bound into
    /// this recorder, and no live CPU slices alias GPU-written buffers during execution.
    pub unsafe fn execute_with_arena_timed<'a>(
        &'a self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
    ) -> Result<MetalDispatchReceipt, MetalFftError>
    where
        'b: 'a,
    {
        // SAFETY: Upheld by caller.
        unsafe { self.execute_with_arena_timed_and_plan(ctx, arena, None) }
    }

    /// Execute all recorded passes with timing telemetry using a precomputed
    /// [`TransientMemoryPlan`] when available.
    ///
    /// # Safety
    ///
    /// Same invariants as [`Self::execute_with_arena_timed`].
    pub unsafe fn execute_with_arena_timed_and_plan<'a>(
        &'a self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
        precomputed_plan: Option<&TransientMemoryPlan>,
    ) -> Result<MetalDispatchReceipt, MetalFftError>
    where
        'b: 'a,
    {
        if self.passes.is_empty() {
            return Ok(MetalDispatchReceipt::default());
        }

        if let Some(res) = self.try_with_inline_specs(|specs| {
            // SAFETY: Upheld by caller.
            unsafe { ctx.execute_batch_timed(specs) }
        }) {
            return Ok(res?);
        }

        let prepared = self.prepare_with_arena_and_plan(ctx, arena, precomputed_plan)?;

        // SAFETY: Upheld by caller.
        unsafe { prepared.execute_timed() }
    }

    /// Execute all recorded passes on an explicit dedicated hardware command queue
    /// ([`MetalQueueKind::Interactive`] or [`MetalQueueKind::Batch`]) and return timing telemetry.
    ///
    /// # Safety
    ///
    /// Same invariants as [`Self::execute_with_arena_timed`].
    pub unsafe fn execute_with_arena_on_queue_and_plan<'a>(
        &'a self,
        ctx: &'static MetalContext,
        arena: Option<&'a SharedMetalBuffer>,
        precomputed_plan: Option<&TransientMemoryPlan>,
        queue_kind: MetalQueueKind,
    ) -> Result<MetalDispatchReceipt, MetalFftError>
    where
        'b: 'a,
    {
        if self.passes.is_empty() {
            return Ok(MetalDispatchReceipt::default());
        }

        if let Some(res) = self.try_with_inline_specs(|specs| {
            // SAFETY: Upheld by caller.
            unsafe { ctx.dispatch_batch_on_queue(specs, queue_kind) }
        }) {
            return Ok(res?);
        }

        let prepared = self.prepare_with_arena_and_plan(ctx, arena, precomputed_plan)?;

        // SAFETY: Upheld by caller.
        unsafe { prepared.execute_on_queue(queue_kind) }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_transpose<'b>(
    pipeline: &'static MetalPipeline,
    src: GraphBuffer<'b>,
    src_offset: usize,
    dst: GraphBuffer<'b>,
    dst_offset: usize,
    rows: usize,
    cols: usize,
    batch: usize,
    rec: &mut PassRecorder<'b>,
) -> Result<(), MetalFftError> {
    let r_u32 = to_u32(rows)?;
    let c_u32 = to_u32(cols)?;
    let b_u32 = to_u32(batch)?;
    let total = batch
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(cols))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total)?;

    let gx = cols.div_ceil(16);
    let gy = rows.div_ceil(16);

    rec.push_threadgroups(
        pipeline,
        &[
            PassBufferBinding::with_offset(0, src, src_offset),
            PassBufferBinding::with_offset(1, dst, dst_offset),
        ],
        2,
        ParamBox::Transpose(TransposeParams {
            rows: r_u32,
            cols: c_u32,
            batch: b_u32,
            _pad: 0,
        }),
        None,
        MtlSize {
            width: gx,
            height: gy,
            depth: batch,
        },
        MtlSize::new_2d(16, 16),
    );

    Ok(())
}
