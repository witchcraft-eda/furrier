//! Thread-local counting-allocator verification that every tier-1 `furrier-core` warm execution
//! loop (1D/2D/3D FFT AoS & split-complex SoA, RFFT/IRFFT, 1D/2D DCT & DST I–IV, 1D/2D NUFFT,
//! and CZT) performs strictly ZERO heap allocations (`alloc_count == 0` post-init).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use furrier_core::{
    Complex32, Complex64, CztPlan, DctNorm, DctPlan, DctPlan2D, DctType, Direction, DstPlan,
    DstPlan2D, DstType, FftPlan, FftPlan2D, FftPlan3D, FftWorkspace, MemBuffer, MemStack,
    NufftOptions, NufftPlan1D, NufftPlan2D, RfftPlan, RfftPlan2D,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

struct ThreadLocalCountingAllocator;

// SAFETY: Delegates directly to `System` while counting allocations on threads with tracking on.
unsafe impl GlobalAlloc for ThreadLocalCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarded to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator;

fn assert_zero_allocs(label: &str, f: impl FnOnce()) {
    ALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    let count = ALLOCS.with(Cell::get);
    assert_eq!(
        count, 0,
        "{label} performed {count} unexpected warm-loop heap allocations"
    );
}

#[test]
fn core_tier1_hot_paths_perform_zero_warm_heap_allocations() {
    let mut ws = FftWorkspace::new();

    // 1. 1D FftPlan<f64> AoS + Split across Fixed, Generated, VerticalFourStep, DifSplit,
    //    FourStep, Rader, and Bluestein.
    for &n in &[60usize, 64, 127, 509, 1024, 4096, 65_536] {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut buf: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.27).cos()))
            .collect();
        let mut re: Vec<f64> = buf.iter().map(|z| z.re).collect();
        let mut im: Vec<f64> = buf.iter().map(|z| z.im).collect();

        // Warm up workspace capacity
        plan.forward_with(&mut buf, &mut ws).unwrap();
        plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();
        plan.forward_split_with(&mut re, &mut im, &mut ws).unwrap();
        plan.inverse_normalized_split_with(&mut re, &mut im, &mut ws)
            .unwrap();

        assert_zero_allocs(&format!("FftPlan<f64>({n}) AoS + Split"), || {
            plan.forward_with(&mut buf, &mut ws).unwrap();
            plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();
            plan.forward_split_with(&mut re, &mut im, &mut ws).unwrap();
            plan.inverse_normalized_split_with(&mut re, &mut im, &mut ws)
                .unwrap();
        });
    }

    // 1b. 1D FftPlan<f32>
    for &n in &[256usize, 4096, 65_536] {
        let plan = FftPlan::<f32>::new(n).unwrap();
        let mut buf: Vec<Complex32> = (0..n)
            .map(|i| Complex32::new(((i as f32) * 0.11).sin(), ((i as f32) * 0.19).cos()))
            .collect();
        plan.forward_with(&mut buf, &mut ws).unwrap();
        assert_zero_allocs(&format!("FftPlan<f32>({n})"), || {
            plan.forward_with(&mut buf, &mut ws).unwrap();
            plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();
        });
    }

    // 2. 1D RfftPlan<f64> & RfftPlan<f32> (even + native odd Fixed/Stockham/Rader/Composite)
    for &n in &[
        3usize, 5, 7, 9, 27, 33, 64, 75, 121, 127, 243, 509, 729, 945, 1023, 1024, 2187, 4096,
        6561, 15625,
    ] {
        let plan = RfftPlan::<f64>::new(n).unwrap();
        let input: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
        let mut spec = vec![Complex64::new(0.0, 0.0); plan.spectrum_len()];
        let mut out = vec![0.0_f64; n];

        plan.forward_with(&input, &mut spec, &mut ws).unwrap();
        plan.inverse_normalized_with(&spec, &mut out, &mut ws)
            .unwrap();

        assert_zero_allocs(&format!("RfftPlan<f64>({n})"), || {
            plan.forward_with(&input, &mut spec, &mut ws).unwrap();
            plan.inverse_normalized_with(&spec, &mut out, &mut ws)
                .unwrap();
        });
    }

    // 2b. 1D Bf16FftPlan (BF16 storage + FP32 compute, including 1e25 high dynamic range)
    for &n in &[16usize, 120, 256, 512] {
        let bf_plan = furrier_core::Bf16FftPlan::new(n).unwrap();
        let mut buf = vec![furrier_core::ComplexBf16::from_f32(1.0e25, -2.5e25); n];

        bf_plan.forward_with(&mut buf, &mut ws).unwrap();
        bf_plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();

        assert_zero_allocs(&format!("Bf16FftPlan({n})"), || {
            bf_plan.forward_with(&mut buf, &mut ws).unwrap();
            bf_plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();
        });
    }

    // 2c. Exact PrunedFftPlan (input-pruned, output-pruned range/strided, and double-pruned)
    {
        let p_in = furrier_core::PrunedFftPlan::<f64>::input_pruned(4096, 256).unwrap();
        let x_in = vec![Complex64::new(0.5, -0.25); 256];
        let mut y_in = vec![Complex64::new(0.0, 0.0); 4096];
        p_in.forward_with(&x_in, &mut y_in, &mut ws).unwrap();
        assert_zero_allocs("PrunedFftPlan::input_pruned(4096, 256)", || {
            p_in.forward_with(&x_in, &mut y_in, &mut ws).unwrap();
            p_in.inverse_normalized_with(&x_in, &mut y_in, &mut ws)
                .unwrap();
        });

        let p_range =
            furrier_core::PrunedFftPlan::<f64>::output_pruned_range(4096, 37, 256).unwrap();
        let x_full = vec![Complex64::new(0.5, -0.25); 4096];
        let mut y_out = vec![Complex64::new(0.0, 0.0); 256];
        p_range.forward_with(&x_full, &mut y_out, &mut ws).unwrap();
        assert_zero_allocs("PrunedFftPlan::output_pruned_range(4096, 256)", || {
            p_range.forward_with(&x_full, &mut y_out, &mut ws).unwrap();
        });

        let p_strided =
            furrier_core::PrunedFftPlan::<f64>::output_pruned_strided(4096, 5, 16, 256).unwrap();
        p_strided
            .forward_with(&x_full, &mut y_out, &mut ws)
            .unwrap();
        assert_zero_allocs("PrunedFftPlan::output_pruned_strided(4096, s=16)", || {
            p_strided
                .forward_with(&x_full, &mut y_out, &mut ws)
                .unwrap();
        });

        let p_double =
            furrier_core::PrunedFftPlan::<f64>::input_output_pruned(16_384, 256, 100, 256).unwrap();
        p_double.forward_with(&x_in, &mut y_out, &mut ws).unwrap();
        assert_zero_allocs(
            "PrunedFftPlan::input_output_pruned(16384, 256, 256)",
            || {
                p_double.forward_with(&x_in, &mut y_out, &mut ws).unwrap();
            },
        );
    }

    // 3. 2D FftPlan2D & RfftPlan2D
    {
        let plan2d = FftPlan2D::<f64>::new(128, 128).unwrap();
        let mut grid = vec![Complex64::new(0.25, -0.5); 128 * 128];
        plan2d.forward_with(&mut grid, &mut ws).unwrap();
        assert_zero_allocs("FftPlan2D<f64>(128x128)", || {
            plan2d.forward_with(&mut grid, &mut ws).unwrap();
            plan2d.inverse_normalized_with(&mut grid, &mut ws).unwrap();
        });

        let rplan2d = RfftPlan2D::<f64>::new(64, 64).unwrap();
        let r_in = vec![0.5_f64; 64 * 64];
        let (sr, sc) = rplan2d.spectrum_shape();
        let mut r_spec = vec![Complex64::new(0.0, 0.0); sr * sc];
        let mut r_out = vec![0.0_f64; 64 * 64];
        rplan2d.forward_with(&r_in, &mut r_spec, &mut ws).unwrap();
        rplan2d
            .inverse_normalized_with(&r_spec, &mut r_out, &mut ws)
            .unwrap();
        assert_zero_allocs("RfftPlan2D<f64>(64x64)", || {
            rplan2d.forward_with(&r_in, &mut r_spec, &mut ws).unwrap();
            rplan2d
                .inverse_normalized_with(&r_spec, &mut r_out, &mut ws)
                .unwrap();
        });
    }

    // 4. 3D FftPlan3D
    {
        let plan3d = FftPlan3D::<f64>::new(16, 16, 16).unwrap();
        let mut vol = vec![Complex64::new(1.0, -0.25); 16 * 16 * 16];
        plan3d.forward_with(&mut vol, &mut ws).unwrap();
        assert_zero_allocs("FftPlan3D<f64>(16^3)", || {
            plan3d.forward_with(&mut vol, &mut ws).unwrap();
            plan3d.inverse_normalized_with(&mut vol, &mut ws).unwrap();
        });
    }

    // 5. 1D & 2D DCT / DST (all Types I-IV, Unnormalized & Ortho)
    for &dct_type in &[
        DctType::Type1,
        DctType::Type2,
        DctType::Type3,
        DctType::Type4,
    ] {
        for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
            let plan = DctPlan::<f64>::new(64, dct_type, norm).unwrap();
            let inp: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.21).cos()).collect();
            let mut out = vec![0.0_f64; 64];
            let mut in_place = inp.clone();

            plan.process_with(&inp, &mut out, &mut ws).unwrap();
            plan.process_in_place_with(&mut in_place, &mut ws).unwrap();

            assert_zero_allocs(&format!("DctPlan({dct_type:?}, {norm:?})"), || {
                plan.process_with(&inp, &mut out, &mut ws).unwrap();
                plan.process_in_place_with(&mut in_place, &mut ws).unwrap();
            });
        }
    }

    for &dst_type in &[
        DstType::Type1,
        DstType::Type2,
        DstType::Type3,
        DstType::Type4,
    ] {
        let plan = DstPlan::<f64>::new(64, dst_type, DctNorm::Ortho).unwrap();
        let inp: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.31).sin()).collect();
        let mut out = vec![0.0_f64; 64];
        plan.process_with(&inp, &mut out, &mut ws).unwrap();
        assert_zero_allocs(&format!("DstPlan({dst_type:?})"), || {
            plan.process_with(&inp, &mut out, &mut ws).unwrap();
        });
    }

    {
        let dct2d = DctPlan2D::<f64>::new(32, 32, DctType::Type2, DctNorm::Ortho).unwrap();
        let dst2d = DstPlan2D::<f64>::new(32, 32, DstType::Type2, DctNorm::Ortho).unwrap();
        let inp: Vec<f64> = (0..1024).map(|i| ((i as f64) * 0.07).sin()).collect();
        let mut out = vec![0.0_f64; 1024];
        dct2d.process_with(&inp, &mut out, &mut ws).unwrap();
        dst2d.process_with(&inp, &mut out, &mut ws).unwrap();
        assert_zero_allocs("DctPlan2D + DstPlan2D (32x32)", || {
            dct2d.process_with(&inp, &mut out, &mut ws).unwrap();
            dst2d.process_with(&inp, &mut out, &mut ws).unwrap();
        });
    }

    // 6. 1D & 2D NUFFT Type 1 & Type 2
    {
        let n1 = NufftPlan1D::<f64>::new(256, NufftOptions::default().with_tol(1e-12)).unwrap();
        let m = 512;
        let x: Vec<f64> = (0..m).map(|i| (i as f64) * 0.011 - 2.5).collect();
        let c: Vec<Complex64> = (0..m)
            .map(|i| Complex64::new(((i as f64) * 0.13).cos(), ((i as f64) * 0.17).sin()))
            .collect();
        let mut modes = vec![Complex64::new(0.0, 0.0); 256];
        let mut evals = vec![Complex64::new(0.0, 0.0); m];
        let mut mem = MemBuffer::new(n1.scratch_req());

        n1.type1_with_stack(
            &x,
            &c,
            &mut modes,
            Direction::Forward,
            MemStack::new(&mut mem),
        )
        .unwrap();
        n1.type2_with_stack(
            &x,
            &modes,
            &mut evals,
            Direction::Inverse,
            MemStack::new(&mut mem),
        )
        .unwrap();

        assert_zero_allocs("NufftPlan1D Type1 + Type2", || {
            n1.type1_with_stack(
                &x,
                &c,
                &mut modes,
                Direction::Forward,
                MemStack::new(&mut mem),
            )
            .unwrap();
            n1.type2_with_stack(
                &x,
                &modes,
                &mut evals,
                Direction::Inverse,
                MemStack::new(&mut mem),
            )
            .unwrap();
        });

        let n2 = NufftPlan2D::<f64>::new(32, 32, NufftOptions::default().with_tol(1e-10)).unwrap();
        let y: Vec<f64> = (0..m).map(|i| (i as f64) * 0.013 - 2.8).collect();
        let mut modes2 = vec![Complex64::new(0.0, 0.0); 32 * 32];
        let mut mem2 = MemBuffer::new(n2.scratch_req());
        n2.type1_with_stack(
            &x,
            &y,
            &c,
            &mut modes2,
            Direction::Forward,
            MemStack::new(&mut mem2),
        )
        .unwrap();
        n2.type2_with_stack(
            &x,
            &y,
            &modes2,
            &mut evals,
            Direction::Inverse,
            MemStack::new(&mut mem2),
        )
        .unwrap();
        assert_zero_allocs("NufftPlan2D Type1 + Type2", || {
            n2.type1_with_stack(
                &x,
                &y,
                &c,
                &mut modes2,
                Direction::Forward,
                MemStack::new(&mut mem2),
            )
            .unwrap();
            n2.type2_with_stack(
                &x,
                &y,
                &modes2,
                &mut evals,
                Direction::Inverse,
                MemStack::new(&mut mem2),
            )
            .unwrap();
        });
    }

    // 7. CZT
    {
        let czt = CztPlan::<f64>::zoom_fft(64, 64, 0.0, 0.25, true).unwrap();
        let inp: Vec<Complex64> = (0..64)
            .map(|i| Complex64::new(((i as f64) * 0.1).cos(), 0.0))
            .collect();
        let mut out = vec![Complex64::new(0.0, 0.0); 64];
        czt.process_with(&inp, &mut out, &mut ws).unwrap();
        assert_zero_allocs("CztPlan<f64>(64 -> 64)", || {
            czt.process_with(&inp, &mut out, &mut ws).unwrap();
        });
    }

    // 8. Apple SME2 ZA-tile MOVA transpose & FMOPA small-DFT / 4-step / 2D / batched FFT paths
    {
        let _ = furrier_core::sme2_available();

        let p16_f32 = FftPlan::<f32>::new(16).unwrap();
        let mut batch16_f32 = vec![Complex32::new(0.5, -0.25); 32 * 16];
        p16_f32
            .process_batch_with(&mut batch16_f32, Direction::Forward, &mut ws)
            .unwrap();
        assert_zero_allocs("SME2 FftPlan<f32> batch 32x16", || {
            p16_f32
                .process_batch_with(&mut batch16_f32, Direction::Forward, &mut ws)
                .unwrap();
            p16_f32
                .inverse_normalized_batch_with(&mut batch16_f32, &mut ws)
                .unwrap();
        });

        let p32_f32 = FftPlan::<f32>::new(32).unwrap();
        let mut batch32_f32 = vec![Complex32::new(0.25, 0.75); 32 * 32];
        p32_f32
            .process_batch_with(&mut batch32_f32, Direction::Forward, &mut ws)
            .unwrap();
        assert_zero_allocs("SME2 FftPlan<f32> batch 32x32", || {
            p32_f32
                .process_batch_with(&mut batch32_f32, Direction::Forward, &mut ws)
                .unwrap();
            p32_f32
                .inverse_normalized_batch_with(&mut batch32_f32, &mut ws)
                .unwrap();
        });

        let p16_f64 = FftPlan::<f64>::new(16).unwrap();
        let mut batch16_f64 = vec![Complex64::new(0.5, -0.25); 16 * 16];
        p16_f64
            .process_batch_with(&mut batch16_f64, Direction::Forward, &mut ws)
            .unwrap();
        assert_zero_allocs("SME2 FftPlan<f64> batch 16x16", || {
            p16_f64
                .process_batch_with(&mut batch16_f64, Direction::Forward, &mut ws)
                .unwrap();
            p16_f64
                .inverse_normalized_batch_with(&mut batch16_f64, &mut ws)
                .unwrap();
        });

        let p256_f32 = FftPlan::<f32>::new(256).unwrap();
        let mut buf256_f32 = vec![Complex32::new(0.3, -0.7); 256];
        p256_f32.forward_with(&mut buf256_f32, &mut ws).unwrap();
        assert_zero_allocs("SME2 fused N=256 f32 4-step FFT", || {
            p256_f32.forward_with(&mut buf256_f32, &mut ws).unwrap();
            p256_f32
                .inverse_normalized_with(&mut buf256_f32, &mut ws)
                .unwrap();
        });

        let p2d_16 = FftPlan2D::<f32>::new(16, 16).unwrap();
        let mut g16 = vec![Complex32::new(0.4, -0.2); 256];
        p2d_16.forward_with(&mut g16, &mut ws).unwrap();
        assert_zero_allocs("SME2 fused 2D 16x16 f32 FFT", || {
            p2d_16.forward_with(&mut g16, &mut ws).unwrap();
            p2d_16.inverse_normalized_with(&mut g16, &mut ws).unwrap();
        });

        let p2d_8 = FftPlan2D::<f64>::new(8, 8).unwrap();
        let mut g8 = vec![Complex64::new(0.4, -0.2); 64];
        p2d_8.forward_with(&mut g8, &mut ws).unwrap();
        assert_zero_allocs("SME2 fused 2D 8x8 f64 FFT", || {
            p2d_8.forward_with(&mut g8, &mut ws).unwrap();
            p2d_8.inverse_normalized_with(&mut g8, &mut ws).unwrap();
        });

        let src_t = vec![Complex64::new(1.0, -2.0); 64 * 64];
        let mut dst_t = vec![Complex64::new(0.0, 0.0); 64 * 64];
        let _ = furrier_core::__internal::bench_transpose_complex_f64(&src_t, &mut dst_t, 64, 64);
        assert_zero_allocs("SME2 ZA-tile MOVA transpose 64x64 f64", || {
            let _ =
                furrier_core::__internal::bench_transpose_complex_f64(&src_t, &mut dst_t, 64, 64);
        });
    }
}
