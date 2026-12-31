//! Allocation-counting verification that repeated Metal FFT & `MetalFftGraph` replay loops
//! perform strictly ZERO Rust heap allocations post-init.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use furrier_core::{Complex32, Direction, Normalization, NufftOptions};
use furrier_metal::{
    ComplexF16, GraphScratch, MetalBf16FftPlan, MetalChannelizer, MetalContext,
    MetalConvolve2DMode, MetalConvolve3DMode, MetalConvolver, MetalConvolver2D, MetalConvolver3D,
    MetalCztPlan, MetalFftGraph, MetalFftPlan, MetalFftPlan2D, MetalFftPlan2dF16, MetalFftPlan3D,
    MetalFftPlan3dF16, MetalNufftPlan1D, MetalQueueKind, MetalRfftPlan, MetalStftPlan,
    MetalTorusPlan, MetalTorusPlanNd, MetalTorusTruncation, MetalWelchPlan, MetalWorkspace,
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
        if std::env::var_os("FURRIER_REQUIRE_METAL").is_some() {
            panic!("FURRIER_REQUIRE_METAL is set, but MetalContext::global() returned None");
        }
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
        let _ = prepared.execute_repeat(2).unwrap();
        let _ = prepared
            .execute_on_queue(MetalQueueKind::Interactive)
            .unwrap();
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

    assert_zero_allocs(
        "PreparedMetalGraph::execute_repeat (8-pass ICB x 2)",
        || {
            for _ in 0..3 {
                // SAFETY: No CPU slice borrows `buf` during GPU execution.
                let _ = unsafe { prepared.execute_repeat(2).unwrap() };
            }
        },
    );

    assert_zero_allocs(
        "PreparedMetalGraph::execute_on_queue (Interactive, 8-pass ICB)",
        || {
            for _ in 0..3 {
                // SAFETY: No CPU slice borrows `buf` during GPU execution.
                let _ = unsafe {
                    prepared
                        .execute_on_queue(MetalQueueKind::Interactive)
                        .unwrap()
                };
            }
        },
    );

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

    // Verify MetalConvolver3D tiled overlap-save performs ZERO warm heap allocations across
    // `prepare_shared` ICB replay, `convolve_batch` PlanIcbCache replay, AND `convolve_batch_with`.
    {
        let kernel = vec![0.008_f32; 5 * 5 * 5];
        let conv3d = MetalConvolver3D::<f32>::with_tile_shape(
            (32, 32, 32),
            &kernel,
            (5, 5, 5),
            MetalConvolve3DMode::Same,
            (32, 32, 32),
        )
        .unwrap();
        let vol_in = ctx.alloc_shared::<f32>(32 * 32 * 32).unwrap();
        let vol_out = ctx.alloc_shared::<f32>(32 * 32 * 32).unwrap();
        let scr3d = ctx.alloc_shared_bytes(conv3d.scratch_bytes(1)).unwrap();

        let prep3d = conv3d.prepare_shared(&vol_in, &vol_out, &scr3d, 1).unwrap();
        assert!(prep3d.uses_indirect_command_buffer());

        // SAFETY: No CPU slice borrows 3D buffers during GPU execution.
        unsafe { prep3d.execute().unwrap() };

        assert_zero_allocs("MetalConvolver3D<f32>::prepare_shared (ICB replay)", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows 3D buffers during GPU execution.
                unsafe { prep3d.execute().unwrap() };
            }
        });

        let host_vol = vec![0.25_f32; 32 * 32 * 32];
        let mut host_out = vec![0.0_f32; 32 * 32 * 32];
        conv3d.convolve_batch(&host_vol, &mut host_out).unwrap();
        assert!(conv3d.uses_indirect_command_buffer());

        assert_zero_allocs(
            "MetalConvolver3D<f32>::convolve_batch (PlanIcbCache)",
            || {
                for _ in 0..5 {
                    conv3d.convolve_batch(&host_vol, &mut host_out).unwrap();
                }
            },
        );

        let mut ws3d = MetalWorkspace::with_context(ctx);
        conv3d
            .convolve_batch_with(&host_vol, &mut host_out, &mut ws3d)
            .unwrap();

        assert_zero_allocs(
            "MetalConvolver3D<f32>::convolve_batch_with (inline PassRecorder)",
            || {
                for _ in 0..5 {
                    conv3d
                        .convolve_batch_with(&host_vol, &mut host_out, &mut ws3d)
                        .unwrap();
                }
            },
        );
    }

    // Verify MetalFftPlan2dF16 & MetalFftPlan3dF16 perform ZERO warm heap allocations on ICB replay.
    {
        let p2d_f16 = MetalFftPlan2dF16::with_context(ctx, 32, 32).unwrap();
        let d2 = ctx.alloc_shared::<ComplexF16>(2 * 32 * 32).unwrap();
        let s2 = ctx.alloc_shared_bytes(p2d_f16.scratch_bytes(2)).unwrap();
        let prep2 = p2d_f16
            .prepare_shared(
                &d2,
                Some(&s2),
                2,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert!(prep2.uses_indirect_command_buffer());

        // SAFETY: No CPU slice borrows 2D FP16 buffers during GPU execution.
        unsafe { prep2.execute().unwrap() };

        assert_zero_allocs("MetalFftPlan2dF16::prepare_shared (ICB replay)", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows 2D FP16 buffers during GPU execution.
                unsafe { prep2.execute().unwrap() };
            }
        });

        let p3d_f16 = MetalFftPlan3dF16::with_context(ctx, 16, 16, 16).unwrap();
        let d3 = ctx.alloc_shared::<ComplexF16>(16 * 16 * 16).unwrap();
        let s3 = ctx.alloc_shared_bytes(p3d_f16.scratch_bytes(1)).unwrap();
        let prep3 = p3d_f16
            .prepare_shared(
                &d3,
                Some(&s3),
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert!(prep3.uses_indirect_command_buffer());

        // SAFETY: No CPU slice borrows 3D FP16 buffers during GPU execution.
        unsafe { prep3.execute().unwrap() };

        assert_zero_allocs("MetalFftPlan3dF16::prepare_shared (ICB replay)", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows 3D FP16 buffers during GPU execution.
                unsafe { prep3.execute().unwrap() };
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

    // Verify FR30 GPU-resident batched 1D NUFFT Type-1 & Type-2 perform ZERO warm heap allocs.
    {
        let n_modes = 128usize;
        let n_pts = 256usize;
        let batch = 8usize;
        let nufft = MetalNufftPlan1D::<f32>::new(n_modes, NufftOptions::new(1e-6)).unwrap();
        let mut x_buf = ctx.alloc_shared::<f32>(n_pts).unwrap();
        for (j, slot) in x_buf.as_mut_slice::<f32>(n_pts).iter_mut().enumerate() {
            *slot = -std::f32::consts::PI
                + (2.0 * std::f32::consts::PI) * ((j as f32) / (n_pts as f32));
        }
        let c_buf = ctx.alloc_shared::<[f32; 2]>(batch * n_pts).unwrap();
        let mut m_buf = ctx.alloc_shared::<[f32; 2]>(batch * n_modes).unwrap();
        let mut e_buf = ctx.alloc_shared::<[f32; 2]>(batch * n_pts).unwrap();
        let mut ws = MetalWorkspace::with_context(ctx);

        // Warm up scratch allocation & pipelines
        nufft
            .execute_type1_batched_shared(
                &x_buf,
                &c_buf,
                &mut m_buf,
                n_pts,
                batch,
                Direction::Forward,
                &mut ws,
            )
            .unwrap();
        nufft
            .execute_type2_batched_shared(
                &x_buf,
                &m_buf,
                &mut e_buf,
                n_pts,
                batch,
                Direction::Inverse,
                &mut ws,
            )
            .unwrap();

        assert_zero_allocs(
            "MetalNufftPlan1D<f32>::execute_type1_batched_shared (GPU-resident)",
            || {
                for _ in 0..5 {
                    nufft
                        .execute_type1_batched_shared(
                            &x_buf,
                            &c_buf,
                            &mut m_buf,
                            n_pts,
                            batch,
                            Direction::Forward,
                            &mut ws,
                        )
                        .unwrap();
                }
            },
        );

        assert_zero_allocs(
            "MetalNufftPlan1D<f32>::execute_type2_batched_shared (GPU-resident)",
            || {
                for _ in 0..5 {
                    nufft
                        .execute_type2_batched_shared(
                            &x_buf,
                            &m_buf,
                            &mut e_buf,
                            n_pts,
                            batch,
                            Direction::Inverse,
                            &mut ws,
                        )
                        .unwrap();
                }
            },
        );
    }

    // Verify FR30 MetalCztPlan, MetalChannelizer, and fused end-to-end
    // `channelize -> zoom + NUFFT -> Welch + STFT` PreparedMetalGraph perform ZERO warm allocs.
    {
        let m_ch = 8usize;
        let num_frames = 256usize;
        let total = m_ch * num_frames;
        let chan = MetalChannelizer::<f32>::new(m_ch, 12, 95.0, 0.85).unwrap();
        let czt = MetalCztPlan::<f32>::zoom_fft(num_frames, 64, -0.15, 0.15, true).unwrap();
        let nufft = MetalNufftPlan1D::<f32>::new(64, NufftOptions::new(1e-6)).unwrap();
        let hann: Vec<f32> = (0..64)
            .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / 64.0).cos()) as f32)
            .collect();
        let welch = MetalWelchPlan::<f32>::new(&hann, 32, 64, true, true).unwrap();
        let stft = MetalStftPlan::<f32>::new(&hann, 32, 64, false).unwrap();

        let wb_buf = ctx.alloc_shared::<[f32; 2]>(total).unwrap();
        let chan_out = ctx.alloc_shared::<[f32; 2]>(total).unwrap();
        let czt_out = ctx.alloc_shared::<[f32; 2]>(m_ch * 64).unwrap();
        let czt_scr = ctx.alloc_shared_bytes(czt.scratch_bytes(m_ch)).unwrap();
        let mut x_buf = ctx.alloc_shared::<f32>(num_frames).unwrap();
        for (j, slot) in x_buf.as_mut_slice::<f32>(num_frames).iter_mut().enumerate() {
            *slot = -std::f32::consts::PI
                + (2.0 * std::f32::consts::PI) * ((j as f32) / (num_frames as f32));
        }
        let nufft_out = ctx.alloc_shared::<[f32; 2]>(m_ch * 64).unwrap();
        let welch_out = ctx.alloc_shared::<f32>(m_ch * welch.bins()).unwrap();
        let stft_out = ctx
            .alloc_shared::<[f32; 2]>(m_ch * stft.frame_count(num_frames) * stft.freq_bins())
            .unwrap();

        let prep_czt = czt
            .prepare_shared(&wb_buf, &czt_out, &czt_scr, m_ch)
            .unwrap();
        // SAFETY: No CPU slice borrows buffers during GPU execution.
        unsafe { prep_czt.execute().unwrap() };
        assert_zero_allocs("MetalCztPlan<f32>::prepare_shared (ICB replay)", || {
            for _ in 0..5 {
                // SAFETY: No CPU slice borrows buffers during GPU execution.
                unsafe { prep_czt.execute().unwrap() };
            }
        });

        let prep_chan = chan
            .prepare_analyze_shared(&wb_buf, &chan_out, None, num_frames)
            .unwrap();
        // SAFETY: No CPU slice borrows buffers during GPU execution.
        unsafe { prep_chan.execute().unwrap() };
        assert_zero_allocs(
            "MetalChannelizer<f32>::prepare_analyze_shared (ICB replay)",
            || {
                for _ in 0..5 {
                    // SAFETY: No CPU slice borrows buffers during GPU execution.
                    unsafe { prep_chan.execute().unwrap() };
                }
            },
        );

        let mut g_dsp = MetalFftGraph::with_context(ctx);
        let t_sub = g_dsp.alloc_transient(total * 8).unwrap();
        let t_real = g_dsp.alloc_transient(total * 4).unwrap();
        g_dsp
            .encode_channelize(&chan, &wb_buf, t_sub, GraphScratch::Auto, num_frames, true)
            .unwrap();
        g_dsp
            .encode_czt(&czt, t_sub, &czt_out, GraphScratch::Auto, m_ch)
            .unwrap();
        g_dsp
            .encode_nufft_type1(
                &nufft,
                &x_buf,
                t_sub,
                &nufft_out,
                num_frames,
                m_ch,
                Direction::Forward,
            )
            .unwrap();
        g_dsp
            .encode_complex_to_real::<f32>(t_sub, t_real, total)
            .unwrap();
        g_dsp
            .encode_welch(
                &welch,
                t_real,
                &welch_out,
                GraphScratch::Auto,
                num_frames,
                m_ch,
                1000.0_f32,
                true,
            )
            .unwrap();
        g_dsp
            .encode_stft(
                &stft,
                t_real,
                &stft_out,
                GraphScratch::Auto,
                num_frames,
                m_ch,
            )
            .unwrap();

        let mut ws = MetalWorkspace::with_context(ctx);
        let prep_dsp = g_dsp.prepare_with_workspace(&mut ws).unwrap();
        assert!(prep_dsp.uses_indirect_command_buffer());
        // SAFETY: No CPU slice borrows buffers during GPU execution.
        unsafe { prep_dsp.execute().unwrap() };

        assert_zero_allocs(
            "Fused DSP Graph (channelize -> zoom + NUFFT -> Welch + STFT ICB)",
            || {
                for _ in 0..5 {
                    // SAFETY: No CPU slice borrows buffers during GPU execution.
                    unsafe { prep_dsp.execute().unwrap() };
                }
            },
        );
    }
}
