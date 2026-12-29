//! Counting-allocator verification that warm multi-threaded [`DistributedPencilGrid`] sweeps
//! (local 1D pencil FFTs + pipelined `LocalPeerTransport` micro-batch `alltoallv` slab exchanges)
//! perform strictly ZERO (`0`) Rust heap allocations post-init.

#![cfg(feature = "distributed")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use furrier::Complex64;
use furrier::distributed::{DistributedPencilGrid, LocalPeerMesh, PencilConfig, PencilTopology};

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

#[test]
fn distributed_pencil_grid_warm_loops_perform_zero_heap_allocations() {
    let (nx, ny, nz) = (32usize, 48usize, 64usize);
    let topo = PencilTopology::new_3d(nx, ny, nz, 2, 2).unwrap();
    let cfg = PencilConfig::new(4);
    let num_ranks = topo.num_ranks();

    let mut shards: Vec<DistributedPencilGrid<f64>> = (0..num_ranks)
        .map(|rank| {
            DistributedPencilGrid::<f64>::from_fn(topo, rank, cfg, |gx, gy, gz| {
                let idx = ((gx * ny + gy) * nz + gz) as f64;
                Complex64::new((idx * 0.03).sin(), (idx * 0.05).cos())
            })
            .unwrap()
        })
        .collect();

    let max_pkt = topo.max_packet_bytes(16, cfg.micro_batches);
    let mut transports = LocalPeerMesh::new(topo, max_pkt, cfg.micro_batches)
        .unwrap()
        .into_endpoints();

    let bar = Arc::new(Barrier::new(num_ranks));

    thread::scope(|s| {
        for (rank, (shard, mut tx)) in shards.iter_mut().zip(transports.drain(..)).enumerate() {
            let b = Arc::clone(&bar);

            s.spawn(move || {
                // Warm-up sweep (forward + inverse_normalized) before counting allocations.
                let _ = shard.forward(&mut tx).unwrap();
                let _ = shard.inverse_normalized(&mut tx).unwrap();

                let leader = b.wait().is_leader();
                if leader {
                    ALLOCS.store(0, Ordering::SeqCst);
                    TRACKING.store(true, Ordering::SeqCst);
                }
                b.wait();

                // 3 full 3D forward + inverse_normalized sweeps (6 overlapped 3D FFTs total!).
                for _ in 0..3 {
                    let _ = shard.forward(&mut tx).unwrap();
                    let _ = shard.inverse_normalized(&mut tx).unwrap();
                }

                let end_leader = b.wait().is_leader();
                if end_leader {
                    TRACKING.store(false, Ordering::SeqCst);
                }
                b.wait();

                assert_eq!(shard.rank(), rank);
            });
        }
    });

    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "warm DistributedPencilGrid + LocalPeerTransport performed {count} heap allocations"
    );
}
