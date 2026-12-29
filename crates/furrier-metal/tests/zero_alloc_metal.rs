//! Allocation-counting verification that repeated Metal FFT & `MetalFftGraph` replay loops
//! perform strictly ZERO Rust heap allocations post-init.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use furrier_core::{Complex32, Direction, Normalization};
use furrier_metal::{
    MetalBf16FftPlan, MetalContext, MetalConvolve2DMode, MetalConvolver, MetalConvolver2D,
    MetalFftGraph, MetalFftPlan, MetalFftPlan2D, MetalFftPlan3D, MetalRfftPlan, MetalTorusPlan,
    MetalTorusPlanNd, MetalTorusTruncation,
};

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
    assert!(
        prepared.uses_indirect_command_buffer(),
        "PreparedMetalGraph must activate hardware MTLIndirectCommandBuffer on Apple Silicon"
    );

    // Warm up GPU command queue & pipelines before counting allocations.
    // SAFETY: No CPU slice borrows `buf` during GPU execution.
    unsafe {
        prepared.execute().unwrap();
        let _ = prepared.execute_timed().unwrap();
        graph.execute().unwrap();
        let _ = graph.execute_timed().unwrap();
    }

    assert_zero_allocs("PreparedMetalGraph::execute (8-pass ICB)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf` during GPU execution.
            unsafe { prepared.execute().unwrap() };
        }
    });

    assert_zero_allocs("PreparedMetalGraph::execute_timed (8-pass ICB)", || {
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

    // Verify PlanIcbCache (host-slice owned ICB), lifetime-checked prepare_*_shared (zero-copy
    // ICB), and inline process_shared ALL perform ZERO warm-loop heap allocations across
    // MetalFftPlan{1D,2D,3D} and MetalTorusPlan{,Nd}.
    let plan1d = MetalFftPlan::<f32>::new(32).unwrap();
    let mut host1d = vec![Complex32::new(1.0, -0.5); 64 * 32];
    plan1d
        .process_batch(&mut host1d, Direction::Forward, Normalization::Unnormalized)
        .unwrap();
    assert!(plan1d.uses_indirect_command_buffer());

    assert_zero_allocs(
        "MetalFftPlan<f32>::process_batch (PlanIcbCache ICB)",
        || {
            for _ in 0..5 {
                plan1d
                    .process_batch(&mut host1d, Direction::Forward, Normalization::Unnormalized)
                    .unwrap();
            }
        },
    );

    let mut buf1d = ctx.alloc_shared::<[f32; 2]>(64 * 32).unwrap();
    let prep1d = plan1d
        .prepare_shared(
            &buf1d,
            None,
            64,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();
    assert!(prep1d.uses_indirect_command_buffer());

    // SAFETY: No CPU slice borrows `buf1d` during GPU execution.
    unsafe { prep1d.execute().unwrap() };

    assert_zero_allocs("MetalFftPlan<f32>::prepare_shared (ICB replay)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf1d` during GPU execution.
            unsafe { prep1d.execute().unwrap() };
        }
    });
    drop(prep1d);

    plan1d
        .process_shared(
            &mut buf1d,
            None,
            64,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();

    assert_zero_allocs("MetalFftPlan<f32>::process_shared (inline)", || {
        for _ in 0..5 {
            plan1d
                .process_shared(
                    &mut buf1d,
                    None,
                    64,
                    Direction::Forward,
                    Normalization::Unnormalized,
                )
                .unwrap();
        }
    });

    // Move plan after populating PlanIcbCache and stress ephemeral SharedMetalBuffer drop/realloc
    // (must never trigger ABA use-after-free or move-invalidation under MTL_DEBUG_LAYER=1).
    let moved_plan1d = Box::new(plan1d);
    moved_plan1d
        .process_batch(&mut host1d, Direction::Forward, Normalization::Unnormalized)
        .unwrap();
    for _ in 0..8 {
        let mut ephemeral = ctx.alloc_shared::<[f32; 2]>(64 * 32).unwrap();
        moved_plan1d
            .process_shared(
                &mut ephemeral,
                None,
                64,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
    }

    let plan2d = MetalFftPlan2D::<f32>::new(64, 64).unwrap();
    let mut host2d = vec![Complex32::new(0.25, 0.75); 4 * 64 * 64];
    plan2d
        .process_batch(&mut host2d, Direction::Forward, Normalization::Unnormalized)
        .unwrap();
    assert!(plan2d.uses_indirect_command_buffer());

    assert_zero_allocs(
        "MetalFftPlan2D<f32>::process_batch (PlanIcbCache ICB)",
        || {
            for _ in 0..5 {
                plan2d
                    .process_batch(&mut host2d, Direction::Forward, Normalization::Unnormalized)
                    .unwrap();
            }
        },
    );

    let buf2d = ctx.alloc_shared::<[f32; 2]>(4 * 64 * 64).unwrap();
    let scr2d = ctx.alloc_shared_bytes(plan2d.scratch_bytes(4)).unwrap();
    let prep2d = plan2d
        .prepare_shared(
            &buf2d,
            Some(&scr2d),
            4,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();
    assert!(prep2d.uses_indirect_command_buffer());

    // SAFETY: No CPU slice borrows `buf2d`/`scr2d` during GPU execution.
    unsafe { prep2d.execute().unwrap() };

    assert_zero_allocs("MetalFftPlan2D<f32>::prepare_shared (ICB replay)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf2d`/`scr2d` during GPU execution.
            unsafe { prep2d.execute().unwrap() };
        }
    });

    let plan3d = MetalFftPlan3D::<f32>::new(16, 16, 16).unwrap();
    let mut host3d = vec![Complex32::new(-0.5, 0.125); 16 * 16 * 16];
    plan3d
        .process_batch(&mut host3d, Direction::Forward, Normalization::Unnormalized)
        .unwrap();
    assert!(plan3d.uses_indirect_command_buffer());

    assert_zero_allocs(
        "MetalFftPlan3D<f32>::process_batch (PlanIcbCache ICB)",
        || {
            for _ in 0..5 {
                plan3d
                    .process_batch(&mut host3d, Direction::Forward, Normalization::Unnormalized)
                    .unwrap();
            }
        },
    );

    let buf3d = ctx.alloc_shared::<[f32; 2]>(16 * 16 * 16).unwrap();
    let scr3d = ctx.alloc_shared_bytes(plan3d.scratch_bytes(1)).unwrap();
    let prep3d = plan3d
        .prepare_shared(
            &buf3d,
            Some(&scr3d),
            1,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();
    assert!(prep3d.uses_indirect_command_buffer());

    // SAFETY: No CPU slice borrows `buf3d`/`scr3d` during GPU execution.
    unsafe { prep3d.execute().unwrap() };

    assert_zero_allocs("MetalFftPlan3D<f32>::prepare_shared (ICB replay)", || {
        for _ in 0..5 {
            // SAFETY: No CPU slice borrows `buf3d`/`scr3d` during GPU execution.
            unsafe { prep3d.execute().unwrap() };
        }
    });

    let torus =
        MetalTorusPlan::<f32>::two_tone(1.0e9, 4, 1.1e9, 4, MetalTorusTruncation::Diamond, 2)
            .unwrap();
    let host_spec_t = vec![Complex32::new(0.5, 0.0); 8 * torus.num_tones()];
    let mut host_real_t = vec![0.0_f32; 8 * torus.num_samples()];
    torus
        .ifft_real_batch(&host_spec_t, &mut host_real_t)
        .unwrap();
    assert!(torus.uses_indirect_command_buffer());

    assert_zero_allocs(
        "MetalTorusPlan<f32>::ifft_real_batch (PlanIcbCache ICB)",
        || {
            for _ in 0..5 {
                torus
                    .ifft_real_batch(&host_spec_t, &mut host_real_t)
                    .unwrap();
            }
        },
    );

    let spec_t = ctx.alloc_shared::<[f32; 2]>(8 * torus.num_tones()).unwrap();
    let real_t = ctx.alloc_shared::<f32>(8 * torus.num_samples()).unwrap();
    let scr_t = ctx.alloc_shared_bytes(torus.scratch_bytes(8)).unwrap();
    let prep_t = torus
        .prepare_ifft_real_shared(&spec_t, &real_t, &scr_t, 8)
        .unwrap();
    assert!(prep_t.uses_indirect_command_buffer());

    // SAFETY: No CPU slice borrows torus buffers during GPU execution.
    unsafe { prep_t.execute().unwrap() };

    assert_zero_allocs(
        "MetalTorusPlan<f32>::prepare_ifft_real_shared (ICB replay)",
        || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows torus buffers during GPU execution.
                unsafe { prep_t.execute().unwrap() };
            }
        },
    );

    let torus_nd = MetalTorusPlanNd::<f32>::new(
        &[1.0e9, 1.1e9, 1.11e9],
        &[2, 1, 1],
        MetalTorusTruncation::Diamond,
        2,
    )
    .unwrap();
    let host_spec_nd = vec![Complex32::new(0.25, 0.0); 4 * torus_nd.num_tones()];
    let mut host_real_nd = vec![0.0_f32; 4 * torus_nd.num_samples()];
    torus_nd
        .ifft_real_batch(&host_spec_nd, &mut host_real_nd)
        .unwrap();
    assert!(torus_nd.uses_indirect_command_buffer());

    assert_zero_allocs(
        "MetalTorusPlanNd<f32>::ifft_real_batch (PlanIcbCache ICB)",
        || {
            for _ in 0..5 {
                torus_nd
                    .ifft_real_batch(&host_spec_nd, &mut host_real_nd)
                    .unwrap();
            }
        },
    );

    let spec_nd = ctx
        .alloc_shared::<[f32; 2]>(4 * torus_nd.num_tones())
        .unwrap();
    let real_nd = ctx.alloc_shared::<f32>(4 * torus_nd.num_samples()).unwrap();
    let scr_nd = ctx.alloc_shared_bytes(torus_nd.scratch_bytes(4)).unwrap();
    let prep_nd = torus_nd
        .prepare_ifft_real_shared(&spec_nd, &real_nd, &scr_nd, 4)
        .unwrap();
    assert!(prep_nd.uses_indirect_command_buffer());

    // SAFETY: No CPU slice borrows torus_nd buffers during GPU execution.
    unsafe { prep_nd.execute().unwrap() };

    assert_zero_allocs(
        "MetalTorusPlanNd<f32>::prepare_ifft_real_shared (ICB replay)",
        || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows torus_nd buffers during GPU execution.
                unsafe { prep_nd.execute().unwrap() };
            }
        },
    );

    let rfft = MetalRfftPlan::<f32>::new(256).unwrap();
    let host_r_in = vec![0.5_f32; 8 * 256];
    let mut host_r_out = vec![Complex32::new(0.0, 0.0); 8 * rfft.spectrum_len()];
    rfft.forward_batch(&host_r_in, &mut host_r_out).unwrap();
    assert!(rfft.uses_indirect_command_buffer());

    assert_zero_allocs(
        "MetalRfftPlan<f32>::forward_batch (PlanIcbCache ICB)",
        || {
            for _ in 0..5 {
                rfft.forward_batch(&host_r_in, &mut host_r_out).unwrap();
            }
        },
    );

    let r_buf = ctx.alloc_shared::<f32>(8 * 256).unwrap();
    let s_buf = ctx
        .alloc_shared::<[f32; 2]>(8 * rfft.spectrum_len())
        .unwrap();
    let prep_rfft = rfft
        .prepare_forward_shared(&r_buf, &s_buf, None, 8)
        .unwrap();
    assert!(prep_rfft.uses_indirect_command_buffer());

    // SAFETY: No CPU slice borrows RFFT buffers during GPU execution.
    unsafe { prep_rfft.execute().unwrap() };

    assert_zero_allocs(
        "MetalRfftPlan<f32>::prepare_forward_shared (ICB replay)",
        || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows RFFT buffers during GPU execution.
                unsafe { prep_rfft.execute().unwrap() };
            }
        },
    );

    // Verify radix-16 SRAM lengths (`256, 1024, 4096`) perform zero warm Rust heap allocations.
    for &n in &[256usize, 1024, 4096] {
        let p = MetalFftPlan::<f32>::new(n).unwrap();
        assert_eq!(p.scratch_bytes(8), 0);

        let mut b = ctx.alloc_shared::<[f32; 2]>(8 * n).unwrap();
        p.process_shared(
            &mut b,
            None,
            8,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();

        let mut g = MetalFftGraph::with_context(ctx);
        p.encode_shared(
            &b,
            None,
            8,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut g,
        )
        .unwrap();
        let prep = g.prepare().unwrap();
        assert!(prep.uses_indirect_command_buffer());

        // SAFETY: No CPU slice borrows `b` during GPU execution.
        unsafe { prep.execute().unwrap() };

        assert_zero_allocs(&format!("MetalFftPlan<f32>({n}) radix-16 SRAM ICB"), || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows `b` during GPU execution.
                unsafe { prep.execute().unwrap() };
            }
        });
    }

    // Verify single-pass fused 1D SRAM convolution + overlap-add perform zero warm heap allocs.
    {
        let kernel = vec![0.25_f32; 65];
        let conv = MetalConvolver::<f32>::new(960, &kernel).unwrap();
        assert!(conv.is_fused_sram());
        assert_eq!(conv.scratch_bytes(8), 0);

        let io = ctx.alloc_shared::<f32>(8 * conv.nfft()).unwrap();
        let mut g = MetalFftGraph::with_context(ctx);
        conv.encode_convolve_shared(&io, None, 8, &mut g).unwrap();
        assert_eq!(g.pass_count(), 1);
        let prep = g.prepare().unwrap();

        // SAFETY: No CPU slice borrows `io` during GPU execution.
        unsafe { prep.execute().unwrap() };

        assert_zero_allocs("MetalConvolver<f32> single-pass SRAM ICB", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows `io` during GPU execution.
                unsafe { prep.execute().unwrap() };
            }
        });

        let sig_in = ctx.alloc_shared::<f32>(4096).unwrap();
        let ola_out = ctx
            .alloc_shared::<f32>(conv.overlap_add_output_len(4096, 960))
            .unwrap();
        let mut g_ola = MetalFftGraph::with_context(ctx);
        conv.encode_overlap_add_shared(&sig_in, &ola_out, None, 4096, 960, &mut g_ola)
            .unwrap();
        let prep_ola = g_ola.prepare().unwrap();

        // SAFETY: No CPU slice borrows `sig_in`/`ola_out` during GPU execution.
        unsafe { prep_ola.execute().unwrap() };

        assert_zero_allocs("MetalConvolver<f32> fused OLA ICB", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows `sig_in`/`ola_out` during GPU execution.
                unsafe { prep_ola.execute().unwrap() };
            }
        });
    }

    // Verify MetalConvolver2D tiled overlap-save performs zero warm heap allocations.
    {
        let kernel = vec![0.04_f32; 25];
        let conv2d = MetalConvolver2D::<f32>::with_tile_shape(
            96,
            96,
            &kernel,
            5,
            5,
            MetalConvolve2DMode::Same,
            64,
            64,
        )
        .unwrap();
        let img_in = ctx.alloc_shared::<f32>(2 * 96 * 96).unwrap();
        let img_out = ctx.alloc_shared::<f32>(2 * 96 * 96).unwrap();
        let scr = ctx.alloc_shared_bytes(conv2d.scratch_bytes(2)).unwrap();

        let mut g2d = MetalFftGraph::with_context(ctx);
        conv2d
            .encode_convolve_shared(&img_in, &img_out, &scr, 2, &mut g2d)
            .unwrap();
        let prep2d = g2d.prepare().unwrap();

        // SAFETY: No CPU slice borrows 2D buffers during GPU execution.
        unsafe { prep2d.execute().unwrap() };

        assert_zero_allocs("MetalConvolver2D<f32> tiled OLS ICB", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows 2D buffers during GPU execution.
                unsafe { prep2d.execute().unwrap() };
            }
        });
    }

    // Verify MetalBf16FftPlan (SRAM + general) performs zero warm heap allocations.
    for &n in &[1024usize, 120] {
        let bf = MetalBf16FftPlan::new(n).unwrap();
        let data = ctx.alloc_shared_bytes(8 * n * 4).unwrap();
        let sb = bf.scratch_bytes(8);
        let scr = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());

        let mut g_bf = MetalFftGraph::with_context(ctx);
        bf.encode_shared(
            &data,
            scr.as_ref(),
            8,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut g_bf,
        )
        .unwrap();
        let prep_bf = g_bf.prepare().unwrap();

        // SAFETY: No CPU slice borrows BF16 buffers during GPU execution.
        unsafe { prep_bf.execute().unwrap() };

        assert_zero_allocs(&format!("MetalBf16FftPlan({n}) ICB"), || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows BF16 buffers during GPU execution.
                unsafe { prep_bf.execute().unwrap() };
            }
        });
    }
}
