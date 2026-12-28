//! Bounded LRU cache of pre-encoded hardware `MTLIndirectCommandBuffer`s paired with pinned
//! Unified-Memory staging/scratch buffers.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use cauldrun_metal::{MetalContext, SharedMetalBuffer};

use crate::MetalFftError;
use crate::msl::MetalFftKernels;

use super::recorder::{PassRecorder, PreparedPasses};

/// Lookup key matching a cached hardware ICB entry with cache-owned pinned Unified-Memory
/// buffers inside [`PlanIcbCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OwnedIcbKey {
    pub op_tag: u32,
    pub batch: usize,
    pub flags: u64,
}

const MAX_PLAN_ICB_ENTRIES: usize = 8;

struct CachedOwnedIcb {
    /// Declared FIRST so `passes` (`MetalComputeGraph`) ALWAYS drops before `bufs`.
    passes: PreparedPasses<'static>,
    /// Heap-pinned Unified-Memory staging/scratch buffers owned exclusively by this ICB entry.
    bufs: [Option<Box<SharedMetalBuffer>>; 3],
    key: OwnedIcbKey,
    last_used: u64,
}

struct PlanIcbCacheInner {
    entries: [Option<CachedOwnedIcb>; MAX_PLAN_ICB_ENTRIES],
    tick: u64,
}

/// Bounded zero-warm-allocation LRU cache of pre-encoded [`cauldrun_metal::MetalComputeGraph`]
/// hardware ICBs paired with heap-pinned Unified-Memory work buffers owned exclusively by each
/// entry.
///
/// Must be declared FIRST in its owning plan struct so cached ICBs drop before any plan-owned
/// heap-pinned constant `Box<SharedMetalBuffer>`s (twiddles, chirps, mapping tables).
pub(crate) struct PlanIcbCache {
    inner: Mutex<Option<Box<PlanIcbCacheInner>>>,
    observed_icb: AtomicBool,
    attempted_icb: AtomicBool,
}

impl PlanIcbCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(None),
            observed_icb: AtomicBool::new(false),
            attempted_icb: AtomicBool::new(false),
        }
    }

    /// Returns `true` if this plan has cached a hardware ICB, or (before first execution) if
    /// `kernels.supports_icb()` confirms live Metal ICB support on this device.
    #[inline]
    pub fn uses_indirect_command_buffer(&self, kernels: &'static MetalFftKernels) -> bool {
        if self.observed_icb.load(Ordering::Relaxed) {
            return true;
        }

        if self.attempted_icb.load(Ordering::Relaxed) {
            return false;
        }

        kernels.supports_icb()
    }

    /// Replay a cached hardware ICB matching `key` with zero Rust heap allocations and zero
    /// `MTLBuffer` allocations, or allocate heap-pinned work buffers (`buf_sizes`, `0` = unused),
    /// pre-encode the hardware ICB, execute, and cache it on a miss.
    ///
    /// # Safety
    ///
    /// Caller must ensure `self` is declared FIRST in its owning plan struct (so cached ICBs drop
    /// before plan-owned constant buffers) AND every plan-owned constant buffer bound by `build`
    /// is heap-pinned (`Box<SharedMetalBuffer>`) so moving the owning plan never invalidates
    /// buffer references stored inside `MetalComputeGraph`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute_owned<'a, T>(
        &'a self,
        ctx: &'static MetalContext,
        key: OwnedIcbKey,
        buf_sizes: [usize; 3],
        state: &mut T,
        build: impl FnOnce(
            [Option<&'a SharedMetalBuffer>; 3],
            &mut PassRecorder<'a>,
        ) -> Result<(), MetalFftError>,
        upload: impl FnOnce(&mut T, &mut [Option<Box<SharedMetalBuffer>>; 3]),
        download: impl FnOnce(&mut T, &[Option<Box<SharedMetalBuffer>>; 3]),
    ) -> Result<(), MetalFftError> {
        // Fast path: take exclusive ownership of a cached entry with zero heap allocations.
        let hit: Option<(usize, CachedOwnedIcb)> = {
            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut found = None;

            if let Some(cache) = guard.as_deref_mut() {
                for (idx, slot) in cache.entries.iter_mut().enumerate() {
                    if slot.as_ref().is_some_and(|entry| entry.key == key) {
                        let mut entry = slot.take().expect("matched Some entry");
                        cache.tick = cache.tick.wrapping_add(1);
                        entry.last_used = cache.tick;
                        found = Some((idx, entry));
                        break;
                    }
                }
            }

            found
        };

        if let Some((slot_idx, mut entry)) = hit {
            upload(state, &mut entry.bufs);

            // SAFETY: We hold exclusive ownership of `entry` (removed from the cache slot), so no
            // CPU thread concurrently accesses `entry.bufs` during GPU execution; all plan constant
            // buffers and `entry.bufs` are heap-pinned and live for the duration of `entry.passes`.
            let res = unsafe { entry.passes.execute() };

            if res.is_ok() {
                download(state, &entry.bufs);
            }

            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            if let Some(cache) = guard.as_deref_mut() {
                if cache.entries[slot_idx].is_none() {
                    cache.entries[slot_idx] = Some(entry);
                } else {
                    let target = Self::pick_evict_slot(&cache.entries);
                    cache.entries[target] = Some(entry);
                }
            }

            return res;
        }

        // Cache miss: allocate heap-pinned work buffers, pre-encode ICB, execute, and cache.
        let mut bufs: [Option<Box<SharedMetalBuffer>>; 3] = [
            if buf_sizes[0] > 0 {
                Some(Box::new(ctx.alloc_shared_bytes(buf_sizes[0])?))
            } else {
                None
            },
            if buf_sizes[1] > 0 {
                Some(Box::new(ctx.alloc_shared_bytes(buf_sizes[1])?))
            } else {
                None
            },
            if buf_sizes[2] > 0 {
                Some(Box::new(ctx.alloc_shared_bytes(buf_sizes[2])?))
            } else {
                None
            },
        ];

        // SAFETY: Each `Box<SharedMetalBuffer>` in `bufs` is heap-pinned and either outlives
        // `prepared` in this stack frame (`prepared` drops before `bufs`) or is moved into
        // `CachedOwnedIcb` where `passes` is declared first and drops strictly before `bufs`.
        let buf_refs: [Option<&'a SharedMetalBuffer>; 3] = [
            bufs[0].as_deref().map(|b| {
                let ptr: *const SharedMetalBuffer = b;
                unsafe { &*ptr }
            }),
            bufs[1].as_deref().map(|b| {
                let ptr: *const SharedMetalBuffer = b;
                unsafe { &*ptr }
            }),
            bufs[2].as_deref().map(|b| {
                let ptr: *const SharedMetalBuffer = b;
                unsafe { &*ptr }
            }),
        ];

        let mut rec = PassRecorder::new();
        build(buf_refs, &mut rec)?;

        if rec.is_empty() {
            upload(state, &mut bufs);
            download(state, &bufs);
            return Ok(());
        }

        let prepared = rec.prepare_with_arena(ctx, None)?;
        let is_icb = prepared.uses_indirect_command_buffer();
        self.attempted_icb.store(true, Ordering::Relaxed);

        upload(state, &mut bufs);

        // SAFETY: `bufs` are exclusively owned here, heap-pinned, and live until after `prepared`
        // finishes executing (and drops before `bufs`).
        let exec_res = unsafe { prepared.execute() };
        if let Err(err) = exec_res {
            drop(prepared);
            return Err(err);
        }

        download(state, &bufs);

        if is_icb {
            self.observed_icb.store(true, Ordering::Relaxed);

            // SAFETY: `CachedOwnedIcb` drops `passes` strictly before `bufs`, all `bufs` and
            // plan constant buffers are heap-pinned (`Box<SharedMetalBuffer>`), and `self` drops
            // before plan constant buffers.
            let static_passes = unsafe { prepared.into_cached_static() };

            let mut guard = self
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let cache = guard.get_or_insert_with(|| {
                Box::new(PlanIcbCacheInner {
                    entries: [const { None }; MAX_PLAN_ICB_ENTRIES],
                    tick: 0,
                })
            });
            cache.tick = cache.tick.wrapping_add(1);
            let tick = cache.tick;
            let slot_idx = Self::pick_evict_slot(&cache.entries);
            cache.entries[slot_idx] = Some(CachedOwnedIcb {
                passes: static_passes,
                bufs,
                key,
                last_used: tick,
            });
        } else {
            drop(prepared);
        }

        Ok(())
    }

    #[inline]
    fn pick_evict_slot(entries: &[Option<CachedOwnedIcb>; MAX_PLAN_ICB_ENTRIES]) -> usize {
        let mut lru_idx = 0usize;
        let mut lru_tick = u64::MAX;

        for (i, slot) in entries.iter().enumerate() {
            match slot {
                None => return i,
                Some(entry) if entry.last_used < lru_tick => {
                    lru_tick = entry.last_used;
                    lru_idx = i;
                }
                Some(_) => {}
            }
        }

        lru_idx
    }
}
