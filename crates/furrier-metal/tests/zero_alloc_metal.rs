//! Allocation-counting verification that repeated Metal FFT & `MetalFftGraph` replay loops
//! perform strictly ZERO Rust heap allocations post-init.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use furrier_core::{Direction, Normalization};
use furrier_metal::{MetalContext, MetalFftGraph, MetalFftPlan};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` and counts Rust heap allocations while tracking.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: Forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: Forwarded to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);

    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "{label} performed {count} unexpected Rust heap allocations"
    );
}

#[test]
fn metal_graph_replay_and_shared_fft_perform_zero_rust_heap_allocations() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };

    let plan = MetalFftPlan::<f32>::new(1024).unwrap();
    let batch = 16usize;
    let mut buf = ctx.alloc_shared::<[f32; 2]>(batch * 1024).unwrap();
    for (i, slot) in buf
        .as_mut_slice::<[f32; 2]>(batch * 1024)
        .iter_mut()
        .enumerate()
    {
        *slot = [((i % 17) as f32) * 0.05, 0.0];
    }

    let mut graph = MetalFftGraph::with_context(ctx);
    for _ in 0..4 {
        plan.encode_shared(
            &buf,
            None,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
        plan.encode_shared(
            &buf,
            None,
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();
    }

    let prepared = graph.prepare().unwrap();

    // Warm up GPU command queue & pipelines before counting allocations.
    // SAFETY: No CPU slice borrows `buf` during GPU execution.
    unsafe {
        prepared.execute().unwrap();
        let _ = prepared.execute_timed().unwrap();
        graph.execute().unwrap();
        let _ = graph.execute_timed().unwrap();
    }

    assert_zero_allocs("PreparedMetalGraph::execute (8 passes)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf` during GPU execution.
            unsafe { prepared.execute().unwrap() };
        }
    });

    assert_zero_allocs("PreparedMetalGraph::execute_timed (8 passes)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf` during GPU execution.
            let _ = unsafe { prepared.execute_timed().unwrap() };
        }
    });

    assert_zero_allocs("MetalFftGraph::execute inline fast path (8 passes)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf` during GPU execution.
            unsafe { graph.execute().unwrap() };
        }
    });

    assert_zero_allocs(
        "MetalFftGraph::execute_timed inline fast path (8 passes)",
        || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows `buf` during GPU execution.
                let _ = unsafe { graph.execute_timed().unwrap() };
            }
        },
    );
}
