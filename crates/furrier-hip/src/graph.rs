//! Captured HIP command graphs ([`HipCapturedPlan`]) and bounded internal multi-pass graph
//! caching for zero-CPU-overhead replay over persistent VRAM buffers.
//!
//! Uses `cauldrun_hip::HipContext::capture_graph` -> `HipGraph::instantiate` -> `HipGraphExec`
//! when the loaded HIP runtime supports command graphs, and gracefully falls back to direct
//! recorded [`HipFlight`] kernel replay when `!ctx.supports_graphs()`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipContext, HipError, HipFlight, HipGraphExec, HipKernelArgs, HipPipeline,
    HipPod,
};
use furrier_core::{FftError, Normalization};

use crate::HipFftError;
use crate::channelizer::HipChannelizer;
use crate::convolve::HipConvolver;
use crate::czt::HipCztPlan;
use crate::kernels::{PrecisionKernels, RfftParams};
use crate::nufft::HipNufftPlan1D;
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::stft::HipStftPlan;
use crate::welch::HipWelchPlan;
use crate::workspace::HipWorkspace;

static NEXT_HIP_GRAPH_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) const fn norm_tag(norm: Normalization) -> u64 {
    match norm {
        Normalization::Unnormalized => 0,
        Normalization::Normalized => 1,
        Normalization::Ortho => 2,
    }
}

/// Per-device capture mutexes serializing HIP stream graph capture calls on the same GPU while
/// allowing independent devices to capture concurrently.
static CAPTURE_LOCKS: OnceLock<Mutex<BTreeMap<i32, Arc<Mutex<()>>>>> = OnceLock::new();

fn capture_lock_for_device(device_id: i32) -> Arc<Mutex<()>> {
    let map_mutex = CAPTURE_LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut map = map_mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(
        map.entry(device_id)
            .or_insert_with(|| Arc::new(Mutex::new(()))),
    )
}

thread_local! {
    /// Reusable per-thread kernel argument packer eliminating steady-state Rust heap allocations
    /// across warm `HipFlight::launch` dispatches.
    static SCRATCH_KERNEL_ARGS: RefCell<HipKernelArgs> = RefCell::new(HipKernelArgs::with_capacity(16));
}

/// A single recorded kernel dispatch used as a lifetime-free fallback when HIP Graphs are
/// unavailable on the loaded runtime.
pub(crate) struct RecordedKernel {
    pub(crate) pipeline: Arc<HipPipeline>,
    pub(crate) grid: Dim3,
    pub(crate) block: Dim3,
    pub(crate) shared_mem_bytes: u32,
    pub(crate) args: HipKernelArgs,
}

/// Sink passed to internal multi-pass encoders so the exact same encoder can either enqueue
/// directly onto a [`HipFlight`] (including during `HipGraph` stream capture) or record a
/// lifetime-free fallback command list when `!ctx.supports_graphs()`.
pub(crate) enum DispatchTarget<'a> {
    Flight(&'a HipFlight),
    Record(&'a mut Vec<RecordedKernel>),
}

impl DispatchTarget<'_> {
    /// Launch or record a 1D kernel with `total_threads` logical work-items.
    ///
    /// # Safety
    /// Caller must guarantee buffer bounds, ABI agreement, and resource lifetimes through
    /// execution completion.
    pub(crate) unsafe fn launch_1d<P: HipPod>(
        &mut self,
        pipeline: &Arc<HipPipeline>,
        buffers: &[(&HipBuffer, usize)],
        param: &P,
        total_threads: usize,
    ) -> Result<(), HipError> {
        if total_threads == 0 {
            return Ok(());
        }
        let total_u32 = u32::try_from(total_threads).map_err(|_| HipError::InvalidArgument {
            message: "HIP 1D dispatch thread count exceeds u32".into(),
        })?;
        let block_x = pipeline.recommended_1d_block_size(total_threads);
        let grid = Dim3::grid_1d_for(total_u32, block_x);
        let block = Dim3::new_1d(block_x);
        // SAFETY: Caller guarantees buffer bounds and lifetimes.
        unsafe { self.launch_explicit(pipeline, buffers, param, grid, block, 0) }
    }

    /// Launch or record a kernel with explicit `(grid, block, shared_mem_bytes)`.
    ///
    /// # Safety
    /// Caller must guarantee buffer bounds, ABI agreement, and resource lifetimes through
    /// execution completion.
    pub(crate) unsafe fn launch_explicit<P: HipPod>(
        &mut self,
        pipeline: &Arc<HipPipeline>,
        buffers: &[(&HipBuffer, usize)],
        param: &P,
        grid: Dim3,
        block: Dim3,
        shared_mem_bytes: usize,
    ) -> Result<(), HipError> {
        let smem_u32 = u32::try_from(shared_mem_bytes).map_err(|_| HipError::InvalidArgument {
            message: "HIP dynamic shared memory exceeds u32".into(),
        })?;
        match self {
            Self::Flight(flight) => SCRATCH_KERNEL_ARGS.with(|cell| {
                let mut args = cell.borrow_mut();
                args.clear();
                for &(buf, off) in buffers {
                    if off == 0 {
                        args.push_buffer(buf);
                    } else {
                        args.push_buffer_offset(buf, off)?;
                    }
                }
                args.push_pod(param);
                // SAFETY: Caller upholds buffer bounds and lifetimes through synchronization.
                unsafe { flight.launch(pipeline, grid, block, smem_u32, &args) }
            }),
            Self::Record(ops) => {
                let mut args = HipKernelArgs::with_capacity(buffers.len() + 1);
                for &(buf, off) in buffers {
                    if off == 0 {
                        args.push_buffer(buf);
                    } else {
                        args.push_buffer_offset(buf, off)?;
                    }
                }
                args.push_pod(param);
                ops.push(RecordedKernel {
                    pipeline: Arc::clone(pipeline),
                    grid,
                    block,
                    shared_mem_bytes: smem_u32,
                    args,
                });
                Ok(())
            }
        }
    }
}

enum CapturedBackend {
    Graph(HipGraphExec),
    Fallback {
        device_id: i32,
        ops: Vec<RecordedKernel>,
    },
}

/// Replayable multi-pass GPU FFT/DSP execution plan captured over persistent VRAM [`HipBuffer`]s.
///
/// Uses a hardware-instantiated [`HipGraphExec`] (`hipGraphLaunch`) whenever
/// [`HipContext::supports_graphs`] is `true`, and seamlessly falls back to direct [`HipFlight`]
/// kernel dispatch otherwise.
pub struct HipCapturedPlan {
    backend: CapturedBackend,
}

impl fmt::Debug for HipCapturedPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipCapturedPlan")
            .field("device_id", &self.device_id())
            .field("uses_graph", &self.uses_graph())
            .field("node_count", &self.node_count())
            .finish()
    }
}

impl HipCapturedPlan {
    /// Capture a sequence of GPU dispatches produced by `encode` into a [`HipCapturedPlan`].
    ///
    /// When `ctx.supports_graphs()` is `true`, captures directly onto a dedicated HIP capture
    /// stream and instantiates a [`HipGraphExec`]. Otherwise records the exact dispatch list for
    /// direct [`HipFlight`] replay.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `encode` or HIP graph capture/instantiation.
    pub(crate) fn capture<F>(ctx: &'static HipContext, mut encode: F) -> Result<Self, HipFftError>
    where
        F: FnMut(&mut DispatchTarget<'_>) -> Result<(), HipFftError>,
    {
        if ctx.supports_graphs() {
            let dev_lock = capture_lock_for_device(ctx.device_id());
            let _cap_guard = dev_lock.lock().ok();
            let mut inner_err: Option<HipFftError> = None;
            let graph_res = ctx.capture_graph(|flight| {
                let mut target = DispatchTarget::Flight(flight);
                match encode(&mut target) {
                    Ok(()) => Ok(()),
                    Err(e) => {
                        let hip_err = match &e {
                            HipFftError::Hip(h) => h.clone(),
                            other => HipError::InvalidArgument {
                                message: other.to_string(),
                            },
                        };
                        inner_err = Some(e);
                        Err(hip_err)
                    }
                }
            });
            if let Some(e) = inner_err {
                return Err(e);
            }
            match graph_res {
                Ok(graph) => {
                    let exec = graph.instantiate()?;
                    return Ok(Self {
                        backend: CapturedBackend::Graph(exec),
                    });
                }
                Err(HipError::Unavailable) => {
                    // Runtime reported graph unavailable during capture; fall through to fallback.
                }
                Err(e) => return Err(e.into()),
            }
        }

        let mut ops = Vec::new();
        {
            let mut target = DispatchTarget::Record(&mut ops);
            encode(&mut target)?;
        }
        Ok(Self {
            backend: CapturedBackend::Fallback {
                device_id: ctx.device_id(),
                ops,
            },
        })
    }

    /// Zero-based HIP device ordinal this captured plan targets.
    #[must_use]
    #[inline]
    pub fn device_id(&self) -> i32 {
        match &self.backend {
            CapturedBackend::Graph(exec) => exec.device_id(),
            CapturedBackend::Fallback { device_id, .. } => *device_id,
        }
    }

    /// Return `true` if this captured plan replays via a hardware [`HipGraphExec`]
    /// (`hipGraphLaunch`), or `false` if it uses the direct [`HipFlight`] fallback.
    #[must_use]
    #[inline]
    pub fn uses_graph(&self) -> bool {
        matches!(self.backend, CapturedBackend::Graph(_))
    }

    /// Number of captured kernel/memory nodes in this plan.
    #[must_use]
    #[inline]
    pub fn node_count(&self) -> usize {
        match &self.backend {
            CapturedBackend::Graph(exec) => exec.node_count(),
            CapturedBackend::Fallback { ops, .. } => ops.len(),
        }
    }

    /// Pre-upload the instantiated graph onto `flight` (`hipGraphUpload`) to avoid lazy upload
    /// latency on the first replay. No-op when using the direct fallback.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `flight` belongs to a different device or upload fails.
    pub fn upload(&self, flight: &HipFlight) -> Result<(), HipFftError> {
        match &self.backend {
            CapturedBackend::Graph(exec) => exec.upload(flight).map_err(Into::into),
            CapturedBackend::Fallback { device_id, .. } => {
                if *device_id != flight.device_id() {
                    return Err(HipError::InvalidArgument {
                        message: "cannot upload HipCapturedPlan onto a different HIP device".into(),
                    }
                    .into());
                }
                Ok(())
            }
        }
    }

    /// Asynchronously replay all captured operations onto `flight`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `flight` belongs to a different device or launch fails.
    ///
    /// # Safety
    /// The originating FFT/DSP plan and every [`HipBuffer`] bound at capture time must remain
    /// alive and free of concurrent data races until `flight` completes.
    pub unsafe fn launch(&self, flight: &HipFlight) -> Result<(), HipFftError> {
        match &self.backend {
            CapturedBackend::Graph(exec) => {
                // SAFETY: Caller guarantees plan and captured buffers remain alive until sync.
                unsafe { exec.launch(flight)? };
                Ok(())
            }
            CapturedBackend::Fallback { device_id, ops } => {
                if *device_id != flight.device_id() {
                    return Err(HipError::InvalidArgument {
                        message: "cannot launch HipCapturedPlan on a different HIP device".into(),
                    }
                    .into());
                }
                for op in ops {
                    // SAFETY: Caller guarantees plan and captured buffers remain alive until sync.
                    unsafe {
                        flight.launch(
                            &op.pipeline,
                            op.grid,
                            op.block,
                            op.shared_mem_bytes,
                            &op.args,
                        )?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Replay all captured operations onto `flight`, bracket with GPU timing events, synchronize
    /// `flight`, and return GPU elapsed execution time in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if replay or synchronization fails.
    ///
    /// # Safety
    /// The originating FFT/DSP plan and every [`HipBuffer`] bound at capture time must remain
    /// alive and free of concurrent data races until this call returns.
    pub unsafe fn launch_and_sync(&self, flight: &HipFlight) -> Result<Option<f32>, HipFftError> {
        match &self.backend {
            CapturedBackend::Graph(exec) => {
                // SAFETY: Caller upholds resource lifetimes through `launch_and_sync`.
                let ms = unsafe { exec.launch_and_sync(flight)? };
                Ok(Some(ms))
            }
            CapturedBackend::Fallback { .. } => {
                flight.record_start()?;
                // SAFETY: Caller upholds resource lifetimes through `flight.synchronize()`.
                let res = unsafe { self.launch(flight) };
                if let Err(err) = res {
                    let _ = flight.synchronize();
                    return Err(err);
                }
                flight.record_end()?;
                flight.synchronize()?;
                Ok(flight.elapsed_ms().ok())
            }
        }
    }

    /// Enqueue `iterations` consecutive replays of this captured plan onto `flight` with zero
    /// mid-loop host synchronization (`HipGraphExec::launch_repeat` when backed by a hardware
    /// graph), bracketed by one hardware `HipEvent` start/end pair, returning total GPU elapsed
    /// time in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if replay or synchronization fails.
    ///
    /// # Safety
    ///
    /// The originating FFT/DSP plan and every [`HipBuffer`] bound at capture time must remain
    /// alive and free of concurrent data races until this call returns.
    pub unsafe fn launch_repeat(
        &self,
        flight: &HipFlight,
        iterations: usize,
    ) -> Result<Option<f32>, HipFftError> {
        if iterations == 0 {
            return Ok(Some(0.0));
        }

        match &self.backend {
            CapturedBackend::Graph(exec) => {
                // SAFETY: Caller upholds resource lifetimes through `launch_repeat`.
                let ms = unsafe { exec.launch_repeat(flight, iterations)? };
                Ok(Some(ms))
            }
            CapturedBackend::Fallback { .. } => {
                flight.record_start()?;

                for _ in 0..iterations {
                    // SAFETY: Caller upholds resource lifetimes through `flight.synchronize()`.
                    if let Err(err) = unsafe { self.launch(flight) } {
                        let _ = flight.synchronize();
                        return Err(err);
                    }
                }

                flight.record_end()?;
                flight.synchronize()?;
                Ok(flight.elapsed_ms().ok())
            }
        }
    }
}

/// Bounded LRU cache of instantiated [`HipGraphExec`]s owned by a plan instance, keyed by
/// exact device buffer addresses, batch count, and operation parameters.
///
/// Only queried while `&self` and all referenced [`HipBuffer`]s are actively borrowed for a
/// synchronous GPU dispatch, ensuring every baked device address is live and exclusive during
/// replay.
#[derive(Default)]
pub(crate) struct PlanGraphCache {
    entries: Box<Mutex<VecDeque<(GraphCacheKey, HipGraphExec)>>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GraphCacheKey {
    pub(crate) op_tag: u32,
    pub(crate) batch: usize,
    pub(crate) addrs: [u64; 6],
    pub(crate) flags: u64,
}

impl GraphCacheKey {
    #[inline]
    pub(crate) const fn from_3(
        op_tag: u32,
        batch: usize,
        addr0: u64,
        addr1: u64,
        addr2: u64,
        flags: u64,
    ) -> Self {
        Self {
            op_tag,
            batch,
            addrs: [addr0, addr1, addr2, 0, 0, 0],
            flags,
        }
    }

    #[inline]
    pub(crate) const fn from_6(op_tag: u32, batch: usize, addrs: [u64; 6], flags: u64) -> Self {
        Self {
            op_tag,
            batch,
            addrs,
            flags,
        }
    }
}

const MAX_PLAN_GRAPH_ENTRIES: usize = 4;

impl PlanGraphCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Replay a cached `HipGraphExec` for `key` if present, or capture + instantiate + cache +
    /// replay `encode` on `ctx` if `ctx.supports_graphs()`.
    ///
    /// Returns `Ok(Some(elapsed_ms))` when executed via graph, or `Ok(None)` if graphs are
    /// unsupported (caller should fall back to direct `encode` on `flight`).
    ///
    /// # Safety
    /// Caller must ensure `self` (owning the plan's constant buffers) and every buffer whose
    /// address appears in `key` remain alive and exclusive until `flight.synchronize()` completes.
    pub(crate) unsafe fn launch_or_capture_sync<F>(
        &self,
        ctx: &'static HipContext,
        flight: &HipFlight,
        key: GraphCacheKey,
        encode: F,
    ) -> Result<Option<Option<f32>>, HipFftError>
    where
        F: FnOnce(&HipFlight) -> Result<(), HipFftError>,
    {
        if !ctx.supports_graphs() {
            return Ok(None);
        }

        // Fast path: cache hit (replay under lock? No — take out or keep lock minimal;
        // launch_and_sync waits on GPU so we pop, execute, and push back at MRU!).
        let cached = {
            if let Ok(mut guard) = self.entries.lock() {
                guard
                    .iter()
                    .position(|(k, _)| *k == key)
                    .and_then(|pos| guard.remove(pos))
                    .map(|(_, exec)| exec)
            } else {
                None
            }
        };

        let exec = if let Some(exec) = cached {
            exec
        } else {
            let dev_lock = capture_lock_for_device(ctx.device_id());
            let _cap_guard = dev_lock.lock().ok();
            let mut inner_err: Option<HipFftError> = None;
            let graph_res = ctx.capture_graph(|cap_flight| match encode(cap_flight) {
                Ok(()) => Ok(()),
                Err(e) => {
                    let hip_err = match &e {
                        HipFftError::Hip(h) => h.clone(),
                        other => HipError::InvalidArgument {
                            message: other.to_string(),
                        },
                    };
                    inner_err = Some(e);
                    Err(hip_err)
                }
            });
            drop(_cap_guard);
            if let Some(e) = inner_err {
                return Err(e);
            }
            match graph_res {
                Ok(graph) => {
                    let exec = graph.instantiate()?;
                    let _ = exec.upload(flight);
                    exec
                }
                Err(HipError::Unavailable | HipError::ExecutionFailed { .. }) => return Ok(None),
                Err(e) => return Err(e.into()),
            }
        };

        // SAFETY: Caller guarantees all referenced plan/device buffers remain live & exclusive
        // until `launch_and_sync` completes.
        let run_res = unsafe { exec.launch_and_sync(flight) };

        if let Ok(mut guard) = self.entries.lock() {
            if guard.len() >= MAX_PLAN_GRAPH_ENTRIES {
                guard.pop_front();
            }
            guard.push_back((key, exec));
        }

        match run_res {
            Ok(ms) => Ok(Some(Some(ms))),
            Err(e) => Err(e.into()),
        }
    }
}

// ---- Composable Multi-Pass Command Graph with Liveness-Interval Transient VRAM Aliasing ----

/// Opaque handle to a graph-managed transient VRAM buffer declared via
/// [`HipFftGraph::alloc_transient`].
///
/// Transient buffers do not allocate VRAM immediately. Instead, [`HipFftGraph`] computes exact
/// `[first_step, last_step]` liveness intervals across all recorded operations and packs
/// non-overlapping transients into a single 256-byte-aligned backing VRAM arena when prepared or
/// executed via [`HipFftGraph::prepare_with_workspace`], [`HipFftGraph::prepare_with_arena`], or
/// [`HipFftGraph::execute_with_workspace`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HipTransientBuffer {
    pub(crate) graph_id: u64,
    pub(crate) id: u32,
    pub(crate) byte_len: usize,
}

impl HipTransientBuffer {
    /// Logical byte size requested when this transient buffer was declared.
    #[must_use]
    #[inline]
    pub const fn byte_len(self) -> usize {
        self.byte_len
    }
}

/// A buffer operand bound into a [`HipFftGraph`]: either a caller-owned VRAM [`HipBuffer`] or a
/// graph-managed [`HipTransientBuffer`] aliased inside the graph's transient VRAM arena.
#[derive(Clone, Copy)]
pub enum HipGraphBuffer<'b> {
    /// Caller-owned VRAM [`HipBuffer`].
    External(&'b HipBuffer),
    /// Graph-managed [`HipTransientBuffer`] allocated from the same [`HipFftGraph`].
    Transient(HipTransientBuffer),
}

impl fmt::Debug for HipGraphBuffer<'_> {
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

impl<'b> HipGraphBuffer<'b> {
    /// Logical byte capacity of this buffer operand.
    #[must_use]
    #[inline]
    pub fn logical_bytes(self) -> usize {
        match self {
            Self::External(buf) => buf.logical_bytes(),
            Self::Transient(t) => t.byte_len,
        }
    }

    /// Return `true` if `self` and `other` refer to the exact same underlying buffer allocation.
    #[must_use]
    #[inline]
    pub fn same_backing(self, other: Self) -> bool {
        match (self, other) {
            (Self::External(a), Self::External(b)) => a.device_addr() == b.device_addr(),
            (Self::Transient(a), Self::Transient(b)) => a.graph_id == b.graph_id && a.id == b.id,
            _ => false,
        }
    }

    /// Resolve this graph operand against an aliased transient VRAM `arena` and per-transient
    /// byte `offsets` table.
    #[inline]
    pub(crate) fn resolve<'a>(
        self,
        arena: Option<&'a HipBuffer>,
        offsets: &[usize],
    ) -> Result<(&'a HipBuffer, usize), HipFftError>
    where
        'b: 'a,
    {
        match self {
            Self::External(buf) => Ok((buf, 0)),
            Self::Transient(t) => {
                let arena = arena.ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "HipFftGraph requires a transient VRAM arena (use prepare_with_workspace / prepare_with_arena)".into(),
                    })
                })?;
                let off = offsets.get(t.id as usize).copied().ok_or_else(|| {
                    HipFftError::Hip(HipError::InvalidArgument {
                        message: "invalid HipTransientBuffer id in HipFftGraph".into(),
                    })
                })?;
                Ok((arena, off))
            }
        }
    }
}

impl<'b> From<&'b HipBuffer> for HipGraphBuffer<'b> {
    #[inline]
    fn from(buf: &'b HipBuffer) -> Self {
        Self::External(buf)
    }
}

impl<'b> From<&'b mut HipBuffer> for HipGraphBuffer<'b> {
    #[inline]
    fn from(buf: &'b mut HipBuffer) -> Self {
        Self::External(buf)
    }
}

impl From<HipTransientBuffer> for HipGraphBuffer<'_> {
    #[inline]
    fn from(buf: HipTransientBuffer) -> Self {
        Self::Transient(buf)
    }
}

/// Scratch buffer policy passed to `encode_*` methods on `furrier-hip` plans when recording into
/// a [`HipFftGraph`].
#[derive(Clone, Copy, Debug)]
pub enum HipGraphScratch<'b> {
    /// Automatically declare a graph-managed [`HipTransientBuffer`] when the operation requires
    /// scratch, allowing [`HipFftGraph`] to alias non-overlapping scratches across operations
    /// inside a single VRAM arena buffer.
    Auto,
    /// Supply no scratch buffer (valid only when the operation requires `0` scratch bytes).
    None,
    /// Use an explicit external [`HipBuffer`] or [`HipTransientBuffer`] as scratch.
    Buffer(HipGraphBuffer<'b>),
}

impl<'b> From<Option<&'b HipBuffer>> for HipGraphScratch<'b> {
    #[inline]
    fn from(buf: Option<&'b HipBuffer>) -> Self {
        match buf {
            Some(b) => Self::Buffer(HipGraphBuffer::External(b)),
            None => Self::None,
        }
    }
}

impl<'b> From<&'b HipBuffer> for HipGraphScratch<'b> {
    #[inline]
    fn from(buf: &'b HipBuffer) -> Self {
        Self::Buffer(HipGraphBuffer::External(buf))
    }
}

impl<'b> From<&'b mut HipBuffer> for HipGraphScratch<'b> {
    #[inline]
    fn from(buf: &'b mut HipBuffer) -> Self {
        Self::Buffer(HipGraphBuffer::External(buf))
    }
}

impl From<HipTransientBuffer> for HipGraphScratch<'_> {
    #[inline]
    fn from(buf: HipTransientBuffer) -> Self {
        Self::Buffer(HipGraphBuffer::Transient(buf))
    }
}

impl<'b> From<HipGraphBuffer<'b>> for HipGraphScratch<'b> {
    #[inline]
    fn from(buf: HipGraphBuffer<'b>) -> Self {
        Self::Buffer(buf)
    }
}

/// Placement of a single live [`HipTransientBuffer`] inside a [`HipFftGraph`]'s aliased VRAM arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipTransientAllocation {
    /// Transient buffer handle.
    pub buffer: HipTransientBuffer,
    /// 256-byte-aligned byte offset inside the backing VRAM arena buffer.
    pub offset: usize,
    /// 256-byte-aligned size reserved for this transient buffer.
    pub aligned_bytes: usize,
    /// First recorded operation index (inclusive) referencing this transient buffer.
    pub first_pass: usize,
    /// Last recorded operation index (inclusive) referencing this transient buffer.
    pub last_pass: usize,
}

/// Computed greedy liveness-interval aliasing plan for all live transient buffers in a
/// [`HipFftGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipTransientMemoryPlan {
    pub(crate) peak_bytes: usize,
    pub(crate) unaliased_bytes: usize,
    pub(crate) allocations: Vec<HipTransientAllocation>,
}

impl HipTransientMemoryPlan {
    /// Total VRAM arena size in bytes required after aliasing non-overlapping transients.
    #[must_use]
    #[inline]
    pub fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// Sum of 256-byte-aligned byte sizes of all live transients if no aliasing were performed.
    #[must_use]
    #[inline]
    pub fn unaliased_bytes(&self) -> usize {
        self.unaliased_bytes
    }

    /// VRAM bytes saved by liveness-interval aliasing (`unaliased_bytes() - peak_bytes()`).
    #[must_use]
    #[inline]
    pub fn savings_bytes(&self) -> usize {
        self.unaliased_bytes.saturating_sub(self.peak_bytes)
    }

    /// Per-transient VRAM arena offsets and liveness intervals.
    #[must_use]
    #[inline]
    pub fn allocations(&self) -> &[HipTransientAllocation] {
        &self.allocations
    }

    /// Look up the assigned VRAM arena byte offset for `buffer`, or `None` if unused.
    #[must_use]
    pub fn offset_of(&self, buffer: HipTransientBuffer) -> Option<usize> {
        self.allocations
            .iter()
            .find(|a| a.buffer == buffer)
            .map(|a| a.offset)
    }
}

type StepEncoder<'b> = Box<
    dyn Fn(&mut DispatchTarget<'_>, Option<&HipBuffer>, &[usize]) -> Result<(), HipFftError> + 'b,
>;

struct GraphStep<'b> {
    transients_used: Vec<u32>,
    encode: StepEncoder<'b>,
}

/// Compiled, lifetime-checked [`HipFftGraph`] backed by a hardware [`HipCapturedPlan`]
/// (`HipGraphExec` with automatic direct-flight fallback) for ultra-low-latency (`<= 10 us`)
/// zero-allocation multi-pass replay on persistent VRAM buffers.
///
/// Created by [`HipFftGraph::prepare`], [`HipFftGraph::prepare_with_arena`], or
/// [`HipFftGraph::prepare_with_workspace`]. Holds lifetime `'a` covering all bound plans,
/// external VRAM [`HipBuffer`]s, and any transient VRAM arena so every replay is memory-safe.
pub struct PreparedHipGraph<'a> {
    captured: HipCapturedPlan,
    step_count: usize,
    memory_plan: HipTransientMemoryPlan,
    _lifetime: PhantomData<&'a ()>,
}

impl fmt::Debug for PreparedHipGraph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedHipGraph")
            .field("step_count", &self.step_count)
            .field("node_count", &self.captured.node_count())
            .field("uses_graph", &self.captured.uses_graph())
            .field("peak_transient_bytes", &self.memory_plan.peak_bytes())
            .finish()
    }
}

impl PreparedHipGraph<'_> {
    /// Number of high-level transform steps recorded in this graph.
    #[must_use]
    #[inline]
    pub fn step_count(&self) -> usize {
        self.step_count
    }

    /// Number of underlying GPU kernel nodes captured in the [`HipCapturedPlan`].
    #[must_use]
    #[inline]
    pub fn node_count(&self) -> usize {
        self.captured.node_count()
    }

    /// Return `true` if backed by a hardware [`HipGraphExec`] (`hipGraphLaunch`).
    #[must_use]
    #[inline]
    pub fn uses_graph(&self) -> bool {
        self.captured.uses_graph()
    }

    /// Return `true` if no operations were recorded.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.step_count == 0
    }

    /// Computed transient VRAM aliasing plan baked into this compiled graph.
    #[must_use]
    #[inline]
    pub fn memory_plan(&self) -> &HipTransientMemoryPlan {
        &self.memory_plan
    }

    /// Pre-upload the instantiated [`HipGraphExec`] onto `flight` (`hipGraphUpload`) to eliminate
    /// lazy upload latency on the first replay.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `flight` targets a different device or upload fails.
    pub fn upload(&self, flight: &HipFlight) -> Result<(), HipFftError> {
        self.captured.upload(flight)
    }

    /// Asynchronously replay all captured operations onto `flight` with zero host allocations.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if launch fails.
    ///
    /// # Safety
    /// Caller must ensure no concurrent GPU stream or host DMA races with the bound VRAM buffers
    /// or transient arena until `flight` completes.
    pub unsafe fn launch(&self, flight: &HipFlight) -> Result<(), HipFftError> {
        // SAFETY: `'a` guarantees all plans and buffers stay alive; caller upholds stream sync.
        unsafe { self.captured.launch(flight) }
    }

    /// Replay all captured operations onto `flight`, synchronize `flight`, and return GPU elapsed
    /// time in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if replay or synchronization fails.
    ///
    /// # Safety
    /// Caller must ensure no concurrent GPU stream or host DMA races with the bound VRAM buffers
    /// or transient arena during this call.
    pub unsafe fn launch_and_sync(&self, flight: &HipFlight) -> Result<Option<f32>, HipFftError> {
        // SAFETY: `'a` guarantees all plans and buffers stay alive; caller upholds exclusivity.
        unsafe { self.captured.launch_and_sync(flight) }
    }

    /// Replay all captured operations `iterations` consecutive times onto `flight` with zero
    /// mid-loop host synchronization (`HipGraphExec::launch_repeat`), returning total GPU elapsed
    /// time in milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if replay or synchronization fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no concurrent GPU stream or host DMA races with the bound VRAM buffers
    /// or transient arena during this call.
    pub unsafe fn launch_repeat(
        &self,
        flight: &HipFlight,
        iterations: usize,
    ) -> Result<Option<f32>, HipFftError> {
        // SAFETY: `'a` guarantees all plans and buffers stay alive; caller upholds exclusivity.
        unsafe { self.captured.launch_repeat(flight, iterations) }
    }

    /// Replay all captured operations `iterations` consecutive times onto `flight` with zero
    /// mid-loop host synchronization and return hardware GPU elapsed duration in nanoseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if replay or synchronization fails.
    ///
    /// # Safety
    ///
    /// Caller must ensure no concurrent GPU stream or host DMA races with the bound VRAM buffers
    /// or transient arena during this call.
    pub unsafe fn launch_repeat_hardware_ns(
        &self,
        flight: &HipFlight,
        iterations: usize,
    ) -> Result<Option<u64>, HipFftError> {
        // SAFETY: `'a` guarantees all plans and buffers stay alive; caller upholds exclusivity.
        let ms = unsafe { self.captured.launch_repeat(flight, iterations)? };

        Ok(ms.and_then(|v| {
            if v.is_finite() && v > 0.0 {
                let ns = (f64::from(v) * 1e6).round();
                Some(ns.clamp(1.0, u64::MAX as f64) as u64)
            } else {
                None
            }
        }))
    }
}

/// Composable HIP command-graph builder with greedy liveness-interval transient VRAM aliasing
/// and hardware [`HipGraphExec`] capture/replay.
///
/// Chaining multiple 1D/2D/3D FFT, RFFT, DCT/DST, and FP16 transforms via `encode_*` methods:
/// 1. Tracks exact `[first_pass, last_pass]` liveness intervals for every [`HipTransientBuffer`]
///    declared via [`Self::alloc_transient`] or [`HipGraphScratch::Auto`], packing non-overlapping
///    intermediates into a single 256-byte-aligned VRAM arena.
/// 2. Compiles the full multi-pass DAG into a single [`PreparedHipGraph`] (`HipGraphExec`),
///    eliminating Windows/WSL2 per-kernel host launch bubbles on repeated replays.
pub struct HipFftGraph<'b> {
    ctx: &'static HipContext,
    graph_id: u64,
    transients: Vec<usize>,
    steps: Vec<GraphStep<'b>>,
}

impl fmt::Debug for HipFftGraph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipFftGraph")
            .field("step_count", &self.steps.len())
            .field("transient_count", &self.transients.len())
            .field("peak_transient_bytes", &self.peak_transient_bytes())
            .finish()
    }
}

impl<'b> HipFftGraph<'b> {
    /// Construct an empty composable HIP command graph bound to [`HipContext::global`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] (`HipError::Unavailable`) if no HIP GPU is available.
    pub fn new() -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Ok(Self::with_context(ctx))
    }

    /// Construct an empty composable HIP command graph bound to `ctx`.
    #[must_use]
    pub fn with_context(ctx: &'static HipContext) -> Self {
        Self {
            ctx,
            graph_id: NEXT_HIP_GRAPH_ID.fetch_add(1, Ordering::Relaxed),
            transients: Vec::new(),
            steps: Vec::new(),
        }
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        self.ctx
    }

    /// Number of high-level transform steps recorded in this graph.
    #[must_use]
    #[inline]
    pub fn pass_count(&self) -> usize {
        self.steps.len()
    }

    /// Return `true` if no operations have been recorded.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Declare a logical transient VRAM buffer of `bytes` bytes scoped to this graph.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::SizeOverflow`) if 256-byte alignment overflows,
    /// or [`HipFftError::ExceedsGpuLimit`] if the transient count exceeds `u32::MAX`.
    pub fn alloc_transient(&mut self, bytes: usize) -> Result<HipTransientBuffer, HipFftError> {
        let _ = checked_align_up(bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let id = u32::try_from(self.transients.len()).map_err(|_| HipFftError::ExceedsGpuLimit)?;
        self.transients.push(bytes);
        Ok(HipTransientBuffer {
            graph_id: self.graph_id,
            id,
            byte_len: bytes,
        })
    }

    /// Compute the greedy first-fit liveness-interval VRAM aliasing layout for all live
    /// transients referenced by recorded steps.
    #[must_use]
    pub fn transient_memory_plan(&self) -> HipTransientMemoryPlan {
        let n = self.transients.len();
        if n == 0 || self.steps.is_empty() {
            return HipTransientMemoryPlan {
                peak_bytes: 0,
                unaliased_bytes: 0,
                allocations: Vec::new(),
            };
        }

        let mut first = vec![usize::MAX; n];
        let mut last = vec![0usize; n];
        for (step_idx, step) in self.steps.iter().enumerate() {
            for &tid in &step.transients_used {
                let i = tid as usize;
                if i < n {
                    if first[i] == usize::MAX {
                        first[i] = step_idx;
                    }
                    last[i] = step_idx;
                }
            }
        }

        // Collect live transients sorted by (first_pass, descending aligned size, id).
        let mut live: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut unaliased_bytes = 0usize;
        for i in 0..n {
            if first[i] == usize::MAX {
                continue;
            }
            let aligned = checked_align_up(self.transients[i], SUB_BUFFER_ALIGN)
                .unwrap_or(self.transients[i]);
            unaliased_bytes = unaliased_bytes.saturating_add(aligned);
            live.push((i, first[i], last[i], aligned));
        }
        live.sort_by(|a, b| {
            a.1.cmp(&b.1)
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut placed: Vec<HipTransientAllocation> = Vec::with_capacity(live.len());
        let mut conflicts: Vec<(usize, usize)> = Vec::with_capacity(live.len());
        let mut peak_bytes = 0usize;

        for (id, f_pass, l_pass, aligned) in live {
            conflicts.clear();
            for p in &placed {
                if p.first_pass <= l_pass && f_pass <= p.last_pass {
                    conflicts.push((p.offset, p.offset.saturating_add(p.aligned_bytes)));
                }
            }
            conflicts.sort_unstable_by_key(|&(start, _)| start);

            let mut cand = 0usize;
            for &(c_start, c_end) in &conflicts {
                if cand.saturating_add(aligned) <= c_start {
                    break;
                }
                if cand < c_end {
                    cand = c_end;
                }
            }
            peak_bytes = peak_bytes.max(cand.saturating_add(aligned));
            placed.push(HipTransientAllocation {
                buffer: HipTransientBuffer {
                    graph_id: self.graph_id,
                    id: id as u32,
                    byte_len: self.transients[id],
                },
                offset: cand,
                aligned_bytes: aligned,
                first_pass: f_pass,
                last_pass: l_pass,
            });
        }

        placed.sort_by_key(|a| a.buffer.id);
        HipTransientMemoryPlan {
            peak_bytes,
            unaliased_bytes,
            allocations: placed,
        }
    }

    /// Minimum VRAM arena size in bytes required after liveness-interval aliasing.
    #[must_use]
    pub fn peak_transient_bytes(&self) -> usize {
        self.transient_memory_plan().peak_bytes()
    }

    /// Sum of 256-byte-aligned sizes of all live transients without aliasing.
    #[must_use]
    pub fn unaliased_transient_bytes(&self) -> usize {
        self.transient_memory_plan().unaliased_bytes()
    }

    /// Discard all recorded operations and transient declarations, keeping vector capacity.
    pub fn clear(&mut self) {
        self.steps.clear();
        self.transients.clear();
    }

    #[inline]
    pub(crate) fn validate_buffer(&self, buf: HipGraphBuffer<'b>) -> Result<(), HipFftError> {
        if let HipGraphBuffer::Transient(t) = buf
            && (t.graph_id != self.graph_id || (t.id as usize) >= self.transients.len())
        {
            return Err(HipError::InvalidArgument {
                message: "HipTransientBuffer belongs to a different HipFftGraph".into(),
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn resolve_scratch(
        &mut self,
        scratch: HipGraphScratch<'b>,
        need_bytes: usize,
        distinct_from: &[HipGraphBuffer<'b>],
        label: &str,
    ) -> Result<Option<HipGraphBuffer<'b>>, HipFftError> {
        for &buf in distinct_from {
            self.validate_buffer(buf)?;
        }
        if need_bytes == 0 {
            if let HipGraphScratch::Buffer(b) = scratch {
                self.validate_buffer(b)?;
            }
            return Ok(None);
        }

        match scratch {
            HipGraphScratch::Auto => {
                let t = self.alloc_transient(need_bytes)?;
                Ok(Some(HipGraphBuffer::Transient(t)))
            }
            HipGraphScratch::Buffer(b) => {
                self.validate_buffer(b)?;
                if distinct_from.iter().any(|&other| other.same_backing(b)) {
                    return Err(HipError::InvalidArgument {
                        message: format!("{label} scratch buffer must be distinct from IO buffers"),
                    }
                    .into());
                }
                if b.logical_bytes() < need_bytes {
                    return Err(HipError::InvalidArgument {
                        message: format!(
                            "HipBuffer too small for {label} scratch ({} < {need_bytes})",
                            b.logical_bytes()
                        ),
                    }
                    .into());
                }
                Ok(Some(b))
            }
            HipGraphScratch::None => Err(HipError::InvalidArgument {
                message: format!("{label} requires a scratch HipBuffer ({need_bytes} bytes)"),
            }
            .into()),
        }
    }

    pub(crate) fn push_step<F>(&mut self, operands: &[HipGraphBuffer<'b>], encode: F)
    where
        F: Fn(&mut DispatchTarget<'_>, Option<&HipBuffer>, &[usize]) -> Result<(), HipFftError>
            + 'b,
    {
        let mut transients_used = Vec::new();
        for &op in operands {
            if let HipGraphBuffer::Transient(t) = op
                && !transients_used.contains(&t.id)
            {
                transients_used.push(t.id);
            }
        }
        self.steps.push(GraphStep {
            transients_used,
            encode: Box::new(encode),
        });
    }

    fn build_offsets(&self, plan: &HipTransientMemoryPlan) -> Vec<usize> {
        let mut offsets = vec![0usize; self.transients.len()];
        for alloc in &plan.allocations {
            offsets[alloc.buffer.id as usize] = alloc.offset;
        }
        offsets
    }

    fn prepare_internal<'a>(
        &'a self,
        arena: Option<&'a HipBuffer>,
    ) -> Result<PreparedHipGraph<'a>, HipFftError>
    where
        'b: 'a,
    {
        let memory_plan = self.transient_memory_plan();
        if memory_plan.peak_bytes > 0 {
            let a = arena.ok_or_else(|| {
                HipFftError::Hip(HipError::InvalidArgument {
                    message: format!(
                        "HipFftGraph uses {} bytes of live transient VRAM; call prepare_with_workspace or prepare_with_arena",
                        memory_plan.peak_bytes
                    ),
                })
            })?;
            if a.logical_bytes() < memory_plan.peak_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFftGraph transient arena too small ({} < {})",
                        a.logical_bytes(),
                        memory_plan.peak_bytes
                    ),
                }
                .into());
            }
        }
        let offsets = self.build_offsets(&memory_plan);
        let captured = HipCapturedPlan::capture(self.ctx, |target| {
            for step in &self.steps {
                (step.encode)(target, arena, &offsets)?;
            }
            Ok(())
        })?;
        Ok(PreparedHipGraph {
            captured,
            step_count: self.steps.len(),
            memory_plan,
            _lifetime: PhantomData,
        })
    }

    /// Compile all recorded passes into a replayable [`PreparedHipGraph`] (`HipGraphExec`)
    /// without a transient arena (requires [`Self::peak_transient_bytes`] `== 0`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if live transients are present or graph capture fails.
    pub fn prepare<'a>(&'a self) -> Result<PreparedHipGraph<'a>, HipFftError>
    where
        'b: 'a,
    {
        self.prepare_internal(None)
    }

    /// Compile all recorded passes into a replayable [`PreparedHipGraph`] (`HipGraphExec`),
    /// backing all live transients with caller-provided `arena` (`>= peak_transient_bytes()`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `arena` is too small or graph capture fails.
    pub fn prepare_with_arena<'a>(
        &'a self,
        arena: &'a HipBuffer,
    ) -> Result<PreparedHipGraph<'a>, HipFftError>
    where
        'b: 'a,
    {
        self.prepare_internal(Some(arena))
    }

    /// Compile all recorded passes into a replayable [`PreparedHipGraph`] (`HipGraphExec`),
    /// backing all live transients with a single aliased arena pooled inside `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if arena allocation or graph capture fails.
    pub fn prepare_with_workspace<'a>(
        &'a self,
        workspace: &'a mut HipWorkspace,
    ) -> Result<PreparedHipGraph<'a>, HipFftError>
    where
        'b: 'a,
    {
        let peak = self.peak_transient_bytes();
        let arena = if peak > 0 {
            Some(workspace.ensure_scratch(peak)?)
        } else {
            None
        };
        self.prepare_internal(arena)
    }

    /// Execute all recorded passes once onto `flight`, synchronize `flight`, and return GPU
    /// elapsed milliseconds (requires [`Self::peak_transient_bytes`] `== 0`).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] on missing arena or execution failure.
    ///
    /// # Safety
    /// Caller must ensure no concurrent GPU stream or host DMA races with bound buffers during
    /// execution.
    pub unsafe fn execute(&self, flight: &HipFlight) -> Result<Option<f32>, HipFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.execute_internal(None, flight) }
    }

    /// Execute all recorded passes once using caller-provided transient `arena`, synchronize
    /// `flight`, and return GPU elapsed milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `arena` is too small or execution fails.
    ///
    /// # Safety
    /// Caller must ensure `arena` is distinct from all external buffers and no concurrent stream
    /// races during execution.
    pub unsafe fn execute_with_arena(
        &self,
        arena: &HipBuffer,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        // SAFETY: Upheld by caller.
        unsafe { self.execute_internal(Some(arena), flight) }
    }

    /// Execute all recorded passes once using `workspace` for both the aliased transient VRAM
    /// arena and execution [`HipFlight`], returning GPU elapsed milliseconds.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if arena allocation or execution fails.
    ///
    /// # Safety
    /// Caller must ensure no concurrent stream or host DMA races with external bound buffers.
    pub unsafe fn execute_with_workspace(
        &self,
        workspace: &mut HipWorkspace,
    ) -> Result<Option<f32>, HipFftError> {
        let peak = self.peak_transient_bytes();
        let (flight, arena) = workspace.acquire_graph_arena(peak)?;
        // SAFETY: `arena` is exclusively owned by `workspace`; caller upholds external buffers.
        let ms = unsafe { self.execute_internal(arena, flight)? };
        workspace.set_last_gpu_ms(ms);
        Ok(ms)
    }

    unsafe fn execute_internal(
        &self,
        arena: Option<&HipBuffer>,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        let memory_plan = self.transient_memory_plan();
        if memory_plan.peak_bytes > 0 {
            let a = arena.ok_or_else(|| {
                HipFftError::Hip(HipError::InvalidArgument {
                    message: format!(
                        "HipFftGraph uses {} bytes of live transient VRAM; call execute_with_workspace or execute_with_arena",
                        memory_plan.peak_bytes
                    ),
                })
            })?;
            if a.logical_bytes() < memory_plan.peak_bytes {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFftGraph transient arena too small ({} < {})",
                        a.logical_bytes(),
                        memory_plan.peak_bytes
                    ),
                }
                .into());
            }
        }
        let offsets = self.build_offsets(&memory_plan);
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        for step in &self.steps {
            (step.encode)(&mut target, arena, &offsets)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Record a GPU pass extracting `Re(src[i])` from `count` complex elements into `dst`,
    /// enabling zero-copy chaining of complex channelizer/CZT/NUFFT outputs into real-input
    /// [`HipWelchPlan`] or [`HipStftPlan`] passes inside the same [`HipFftGraph`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow, [`HipFftError::ExceedsGpuLimit`] if `count`
    /// exceeds `u32::MAX`, or [`HipFftError::Hip`] if buffer capacities are insufficient.
    pub fn encode_complex_to_real<S: HipScalar>(
        &mut self,
        src: impl Into<HipGraphBuffer<'b>>,
        dst: impl Into<HipGraphBuffer<'b>>,
        count: usize,
        precision: HipFftPrecision,
    ) -> Result<(), HipFftError> {
        if count == 0 {
            return Ok(());
        }

        let src_buf = src.into();
        let dst_buf = dst.into();
        self.validate_buffer(src_buf)?;
        self.validate_buffer(dst_buf)?;

        let prec = S::resolve_precision(self.ctx, precision);
        let need_src = count
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let need_dst = count
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;

        if src_buf.logical_bytes() < need_src || dst_buf.logical_bytes() < need_dst {
            return Err(HipError::InvalidArgument {
                message: "HipBuffer too small for encode_complex_to_real".into(),
            }
            .into());
        }

        let kernels = PrecisionKernels::for_precision(prec)?;
        let params = RfftParams {
            n: to_u32(count)?,
            half_n: 0,
            spec_len: 0,
            batch: 1,
            scale_hi: 1.0,
            scale_lo: 0.0,
            scale_f64: 1.0,
        };

        self.push_step(&[src_buf, dst_buf], move |target, arena, offsets| {
            let sb = src_buf.resolve(arena, offsets)?;
            let db = dst_buf.resolve(arena, offsets)?;
            // SAFETY: Validated buffer bounds and graph lifetime `'b`.
            unsafe {
                target.launch_1d(&kernels.complex_to_real, &[sb, db], &params, count)?;
            }
            Ok(())
        });

        Ok(())
    }

    /// Composable graph helper delegating to [`HipWelchPlan::encode_welch_device`].
    ///
    /// # Errors
    ///
    /// See [`HipWelchPlan::encode_welch_device`].
    pub fn encode_welch<S: HipScalar>(
        &mut self,
        plan: &'b HipWelchPlan<S>,
        signal: impl Into<HipGraphBuffer<'b>>,
        psd_f64_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        signal_len: usize,
        sample_rate_hz: S,
    ) -> Result<(), HipFftError> {
        plan.encode_welch_device(
            signal,
            psd_f64_out,
            scratch,
            signal_len,
            sample_rate_hz,
            self,
        )
    }

    /// Composable graph helper delegating to [`HipStftPlan::encode_stft_device`].
    ///
    /// # Errors
    ///
    /// See [`HipStftPlan::encode_stft_device`].
    pub fn encode_stft<S: HipScalar>(
        &mut self,
        plan: &'b HipStftPlan<S>,
        signal: impl Into<HipGraphBuffer<'b>>,
        spec_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        signal_len: usize,
    ) -> Result<(), HipFftError> {
        plan.encode_stft_device(signal, spec_out, scratch, signal_len, self)
    }

    /// Composable graph helper delegating to [`HipConvolver::encode_convolve_device`].
    ///
    /// # Errors
    ///
    /// See [`HipConvolver::encode_convolve_device`].
    pub fn encode_convolve<S: HipScalar>(
        &mut self,
        plan: &'b HipConvolver<S>,
        signal: impl Into<HipGraphBuffer<'b>>,
        out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        signal_len: usize,
    ) -> Result<(), HipFftError> {
        plan.encode_convolve_device(signal, out, scratch, signal_len, self)
    }

    /// Composable graph helper delegating to [`HipCztPlan::encode_device`].
    ///
    /// # Errors
    ///
    /// See [`HipCztPlan::encode_device`].
    pub fn encode_czt<S: HipScalar>(
        &mut self,
        plan: &'b HipCztPlan<S>,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
    ) -> Result<(), HipFftError> {
        plan.encode_device(input, output, scratch, batch, self)
    }

    /// Composable graph helper delegating to [`HipCztPlan::encode_real_device`].
    ///
    /// # Errors
    ///
    /// See [`HipCztPlan::encode_real_device`].
    pub fn encode_czt_real<S: HipScalar>(
        &mut self,
        plan: &'b HipCztPlan<S>,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
    ) -> Result<(), HipFftError> {
        plan.encode_real_device(input, output, scratch, batch, self)
    }

    /// Composable graph helper delegating to [`HipChannelizer::encode_analyze_device`] (frame-major)
    /// or [`HipChannelizer::encode_analyze_channel_major_device`] when `channel_major` is `true`.
    ///
    /// # Errors
    ///
    /// See [`HipChannelizer::encode_analyze_device`].
    pub fn encode_channelize<S: HipScalar>(
        &mut self,
        plan: &'b HipChannelizer<S>,
        input: impl Into<HipGraphBuffer<'b>>,
        output: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        num_frames: usize,
        channel_major: bool,
    ) -> Result<(), HipFftError> {
        if channel_major {
            plan.encode_analyze_channel_major_device(input, output, scratch, num_frames, self)
        } else {
            plan.encode_analyze_device(input, output, scratch, num_frames, self)
        }
    }

    /// Composable graph helper delegating to [`HipNufftPlan1D::encode_type1_batched_device`].
    ///
    /// # Errors
    ///
    /// See [`HipNufftPlan1D::encode_type1_batched_device`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_nufft<S: HipScalar>(
        &mut self,
        plan: &'b HipNufftPlan1D<S>,
        x: impl Into<HipGraphBuffer<'b>>,
        strengths: impl Into<HipGraphBuffer<'b>>,
        modes_out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        n_pts: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        plan.encode_type1_batched_device(x, strengths, modes_out, scratch, n_pts, batch, self)
    }

    /// Composable graph helper delegating to [`HipNufftPlan1D::encode_type2_batched_device`].
    ///
    /// # Errors
    ///
    /// See [`HipNufftPlan1D::encode_type2_batched_device`].
    #[allow(clippy::too_many_arguments)]
    pub fn encode_nufft_type2<S: HipScalar>(
        &mut self,
        plan: &'b HipNufftPlan1D<S>,
        modes: impl Into<HipGraphBuffer<'b>>,
        x: impl Into<HipGraphBuffer<'b>>,
        out: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        n_pts: usize,
        batch: usize,
    ) -> Result<(), HipFftError> {
        plan.encode_type2_batched_device(modes, x, out, scratch, n_pts, batch, self)
    }
}
