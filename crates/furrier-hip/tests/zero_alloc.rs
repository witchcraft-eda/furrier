//! Zero-allocation steady-state verification for `furrier-hip` warm GPU execution loops.
//!
//! Installs a thread-local counting `GlobalAlloc` wrapper and asserts `alloc_count == 0`
//! post-warmup across tier-1 HIP transforms (both pre-warmed `HipWorkspace` host-slice loops,
//! VRAM-resident `*_device` / `enqueue_*` loops, `HipCapturedPlan`, and `PreparedHipGraph`
//! replays).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use broomstick_complex::{Complex32, Complex64};
use furrier_core::{DctNorm, DctType, Direction, DstType, Normalization};
use furrier_hip::{
    HipApftPlan, HipContext, HipConvolver, HipDctPlan, HipDctPlan2D, HipDstPlan, HipDstPlan2D,
    HipFftGraph, HipFftPlan, HipFftPlan2D, HipFftPlan3D, HipFftPlanF16, HipGraphScratch,
    HipNufftPlan1D, HipRfftPlan, HipStftPlan, HipWorkspace, complex32_to_f16_bits,
    hip_disabled_by_env,
};
use furrier_spectral::{StftOptions, Window};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to `std::alloc::System` while incrementing a thread-local counter
// when counting is enabled on the current thread.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarded to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|active| {
            if active.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarded to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_alloc(label: &str, mut f: impl FnMut()) {
    // Warm up caches, thread-local scratch args, and HipWorkspace slabs before counting.
    f();
    ALLOC_COUNT.with(|c| c.set(0));
    COUNTING.with(|a| a.set(true));
    for _ in 0..4 {
        f();
    }
    COUNTING.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    assert_eq!(
        count, 0,
        "warm-loop heap allocations detected in {label}: alloc_count = {count}"
    );
}

#[test]
fn hip_zero_alloc_warm_loops() {
    if hip_disabled_by_env() {
        assert!(HipContext::global().is_none());
        return;
    }
    let Some(ctx) = HipContext::global() else {
        return;
    };

    let flight = ctx.create_flight().expect("flight");
    let mut ws = HipWorkspace::with_context(ctx).expect("workspace");

    // 1. 1D Complex FFT (Wave32Small, Wave32Lds, FourStepWave32, ThreeStep) host-with & device
    for &n in &[256usize, 1024, 8192, 65536] {
        let plan_f32 = HipFftPlan::<f32>::new(n).unwrap();
        let mut h32 = vec![Complex32::new(1.0, -0.5); n];
        assert_zero_alloc(&format!("HipFftPlan<f32>::forward_with({n})"), || {
            plan_f32.forward_with(&mut h32, &mut ws).unwrap();
        });

        let mut d32 = ctx.alloc_device_bytes(n * 8).unwrap();
        let sb = plan_f32.scratch_bytes(1);
        let mut s32 = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        assert_zero_alloc(&format!("HipFftPlan<f32>::process_device({n})"), || {
            plan_f32
                .process_device(
                    &mut d32,
                    s32.as_mut(),
                    1,
                    Direction::Forward,
                    Normalization::Unnormalized,
                    &flight,
                )
                .unwrap();
        });

        let plan_f64 = HipFftPlan::<f64>::new(n).unwrap();
        let mut h64 = vec![Complex64::new(1.0, -0.5); n];
        assert_zero_alloc(&format!("HipFftPlan<f64>::forward_with({n})"), || {
            plan_f64.forward_with(&mut h64, &mut ws).unwrap();
        });
    }

    // 2. 1D RFFT / IRFFT (fused LDS & multi-pass)
    for &n in &[1024usize, 16384] {
        let rfft = HipRfftPlan::<f32>::new(n).unwrap();
        let x = vec![0.5f32; n];
        let mut spec = vec![Complex32::new(0.0, 0.0); rfft.spectrum_len()];
        let mut back = vec![0.0f32; n];
        assert_zero_alloc(
            &format!("HipRfftPlan<f32>::forward+inverse_with({n})"),
            || {
                rfft.forward_with(&x, &mut spec, &mut ws).unwrap();
                rfft.inverse_normalized_with(&spec, &mut back, &mut ws)
                    .unwrap();
            },
        );

        let d_in = ctx.alloc_device_bytes(n * 4).unwrap();
        let mut d_sp = ctx.alloc_device_bytes(rfft.spectrum_len() * 8).unwrap();
        let sb = rfft.scratch_bytes(1);
        let mut d_sc = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        assert_zero_alloc(&format!("HipRfftPlan<f32>::forward_device({n})"), || {
            rfft.forward_device(&d_in, &mut d_sp, d_sc.as_mut(), 1, &flight)
                .unwrap();
        });
    }

    // 3. 2D & 3D Complex FFT
    {
        let p2d = HipFftPlan2D::<f32>::new(64, 64).unwrap();
        let mut h2 = vec![Complex32::new(0.25, 0.75); 64 * 64];
        assert_zero_alloc("HipFftPlan2D<f32>::forward_with(64x64)", || {
            p2d.forward_with(&mut h2, &mut ws).unwrap();
        });

        let p3d = HipFftPlan3D::<f32>::new(32, 32, 32).unwrap();
        let mut h3 = vec![Complex32::new(0.25, 0.75); 32 * 32 * 32];
        assert_zero_alloc("HipFftPlan3D<f32>::forward_with(32^3)", || {
            p3d.forward_with(&mut h3, &mut ws).unwrap();
        });
    }

    // 4. 1D & 2D DCT / DST (f32 & ds_float2)
    {
        let dct1 = HipDctPlan::<f64>::new(256, DctType::Type2, DctNorm::Ortho).unwrap();
        let dst1 = HipDstPlan::<f64>::new(256, DstType::Type2, DctNorm::Ortho).unwrap();
        let x = vec![0.5f64; 256];
        let mut y = vec![0.0f64; 256];
        assert_zero_alloc("HipDctPlan<f64>::process_batch_with(256)", || {
            dct1.process_batch_with(&x, &mut y, &mut ws).unwrap();
        });
        assert_zero_alloc("HipDstPlan<f64>::process_batch_with(256)", || {
            dst1.process_batch_with(&x, &mut y, &mut ws).unwrap();
        });

        let d_in = ctx.alloc_device_bytes(256 * 8).unwrap();
        let mut d_out = ctx.alloc_device_bytes(256 * 8).unwrap();
        let mut d_sc = ctx.alloc_device_bytes(dct1.scratch_bytes(1)).unwrap();
        assert_zero_alloc("HipDctPlan<f64>::process_device(256)", || {
            dct1.process_device(&d_in, &mut d_out, &mut d_sc, 1, &flight)
                .unwrap();
        });

        let dct2 = HipDctPlan2D::<f32>::new(32, 32, DctType::Type2, DctNorm::Ortho).unwrap();
        let dst2 = HipDstPlan2D::<f32>::new(32, 32, DstType::Type2, DctNorm::Ortho).unwrap();
        let x2 = vec![0.5f32; 32 * 32];
        let mut y2 = vec![0.0f32; 32 * 32];
        assert_zero_alloc("HipDctPlan2D<f32>::process_batch_with(32x32)", || {
            dct2.process_batch_with(&x2, &mut y2, &mut ws).unwrap();
        });
        assert_zero_alloc("HipDstPlan2D<f32>::process_batch_with(32x32)", || {
            dst2.process_batch_with(&x2, &mut y2, &mut ws).unwrap();
        });
    }

    // 5. FP16 single-pass LDS FFT (N = 4096)
    {
        let pf16 = HipFftPlanF16::new(4096).unwrap();
        let mut bits = vec![complex32_to_f16_bits(Complex32::new(0.01, -0.02)); 4096];
        assert_zero_alloc("HipFftPlanF16::forward_bits_batch_with(4096)", || {
            pf16.forward_bits_batch_with(&mut bits, &mut ws).unwrap();
        });
        let mut d16 = ctx.alloc_device_bytes(4096 * 4).unwrap();
        assert_zero_alloc("HipFftPlanF16::execute_f16_bits_device(4096)", || {
            pf16.execute_f16_bits_device(
                &mut d16,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
                &flight,
            )
            .unwrap();
        });
    }

    // 6. HipConvolver, HipStftPlan, HipApftPlan, HipNufftPlan1D VRAM-resident warm loops
    {
        let ker = vec![0.25f32; 64];
        let sig_len = 1024usize;
        let conv = HipConvolver::<f32>::new(&ker, Some(128)).unwrap();
        let d_in = ctx.alloc_device_bytes(sig_len * 4).unwrap();
        let mut d_out = ctx
            .alloc_device_bytes((sig_len + ker.len() - 1) * 4)
            .unwrap();
        let mut d_sc = ctx
            .alloc_device_bytes(conv.device_scratch_bytes(sig_len))
            .unwrap();
        assert_zero_alloc("HipConvolver<f32>::convolve_full_device", || {
            conv.convolve_full_device(&d_in, sig_len, &mut d_out, &mut d_sc, &flight)
                .unwrap();
        });
    }
    {
        let opts = StftOptions::new(256, 64)
            .with_nfft(512)
            .with_window(Window::Hann);
        let stft = HipStftPlan::<f32>::new(opts).unwrap();
        let sig_len = 1024usize;
        let num_frames = stft.frame_count(sig_len);
        let d_in = ctx.alloc_device_bytes(sig_len * 4).unwrap();
        let mut d_out = ctx
            .alloc_device_bytes(num_frames * stft.freq_bins() * 8)
            .unwrap();
        let mut d_sc = ctx
            .alloc_device_bytes(stft.stft_scratch_bytes(sig_len))
            .unwrap();
        assert_zero_alloc("HipStftPlan<f32>::stft_device", || {
            stft.stft_device(&d_in, sig_len, &mut d_out, &mut d_sc, &flight)
                .unwrap();
        });
    }
    {
        let freqs = [0.0, 1e6, 2e6, 2.4e9, 2.401e9];
        let apft = HipApftPlan::<f32>::new(&freqs).unwrap();
        let batch = 16usize;
        let d_sp = ctx
            .alloc_device_bytes(batch * apft.num_tones() * 8)
            .unwrap();
        let mut d_tm = ctx
            .alloc_device_bytes(batch * apft.num_samples() * 4)
            .unwrap();
        assert_zero_alloc("HipApftPlan<f32>::inverse_real_batch_device", || {
            apft.inverse_real_batch_device(&d_sp, &mut d_tm, batch, &flight)
                .unwrap();
        });
        let mut h_tm = vec![0.0f32; batch * apft.num_samples()];
        let h_sp = vec![Complex32::new(0.5, 0.0); batch * apft.num_tones()];
        assert_zero_alloc("HipApftPlan<f32>::inverse_real_batch_with", || {
            apft.inverse_real_batch_with(&h_sp, &mut h_tm, &mut ws)
                .unwrap();
        });
    }
    {
        let n_pts = 128usize;
        let nufft = HipNufftPlan1D::<f32>::new(64, -1).unwrap();
        let d_x = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let d_c = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_out = ctx.alloc_device_bytes(64 * 8).unwrap();
        let mut d_sc = ctx
            .alloc_device_bytes(nufft.device_scratch_bytes())
            .unwrap();
        assert_zero_alloc("HipNufftPlan1D<f32>::type1_device", || {
            nufft
                .type1_device(&d_x, &d_c, n_pts, &mut d_out, &mut d_sc, &flight)
                .unwrap();
        });
    }

    // 7. Composable HipFftGraph -> PreparedHipGraph zero-alloc replay
    {
        let n = 1024usize;
        let batch = 4usize;
        let rfft = HipRfftPlan::<f32>::new(n).unwrap();
        let dct_f = HipDctPlan::<f32>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
        let dct_i = HipDctPlan::<f32>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
        let d_in = ctx.alloc_device_bytes(batch * n * 4).unwrap();
        let d_out = ctx.alloc_device_bytes(batch * n * 4).unwrap();

        let mut graph = HipFftGraph::with_context(ctx);
        let t_spec = graph
            .alloc_transient(batch * rfft.spectrum_len() * 8)
            .unwrap();
        let t_mid = graph.alloc_transient(batch * n * 4).unwrap();
        let t_dct = graph.alloc_transient(batch * n * 4).unwrap();
        rfft.encode_forward_device(&d_in, t_spec, HipGraphScratch::Auto, batch, &mut graph)
            .unwrap();
        rfft.encode_inverse_device(
            t_spec,
            t_mid,
            HipGraphScratch::Auto,
            batch,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();
        dct_f
            .encode_device(t_mid, t_dct, HipGraphScratch::Auto, batch, &mut graph)
            .unwrap();
        dct_i
            .encode_device(t_dct, &d_out, HipGraphScratch::Auto, batch, &mut graph)
            .unwrap();

        let arena = ctx
            .alloc_device_bytes(graph.peak_transient_bytes())
            .unwrap();
        let prepared = graph.prepare_with_arena(&arena).unwrap();
        prepared.upload(&flight).unwrap();

        assert_zero_alloc("PreparedHipGraph::launch_and_sync (8 nodes)", || {
            // SAFETY: `graph`, `arena`, `d_in`, `d_out` stay live and exclusive across sync.
            unsafe { prepared.launch_and_sync(&flight).unwrap() };
        });
    }
}
