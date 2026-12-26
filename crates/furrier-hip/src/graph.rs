//! Captured HIP command graphs ([`HipCapturedPlan`]) and bounded internal multi-pass graph
//! caching for zero-CPU-overhead replay over persistent VRAM buffers.
//!
//! Uses `cauldrun_hip::HipContext::capture_graph` -> `HipGraph::instantiate` -> `HipGraphExec`
//! when the loaded HIP runtime supports command graphs, and gracefully falls back to direct
//! recorded [`HipFlight`] kernel replay when `!ctx.supports_graphs()`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipContext, HipError, HipFlight, HipGraphExec, HipKernelArgs, HipPipeline,
    HipPod,
};

use crate::HipFftError;
use furrier_core::Normalization;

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
        let mut args = HipKernelArgs::with_capacity(buffers.len() + 1);
        for &(buf, off) in buffers {
            if off == 0 {
                args.push_buffer(buf);
            } else {
                args.push_buffer_offset(buf, off)?;
            }
        }
        args.push_pod(param);

        match self {
            Self::Flight(flight) => {
                // SAFETY: Caller upholds buffer bounds and lifetimes through synchronization.
                unsafe { flight.launch(pipeline, grid, block, smem_u32, &args) }
            }
            Self::Record(ops) => {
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
