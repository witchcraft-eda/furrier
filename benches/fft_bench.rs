//! CPU vs GPU (Metal / AMD HIP) FFT throughput benchmark.

use std::hint::black_box;
use std::time::Instant;

use furrier::prelude::*;

fn main() {
    let sizes = [256usize, 1024, 4096, 16384];

    for &n in &sizes {
        let plan64 = FftPlan::<f64>::new(n).unwrap();
        let mut buf64: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((i as f64 * 0.1).sin(), 0.0))
            .collect();
        let mut mem64 = MemBuffer::new(plan64.scratch_req());
        let iters = (200_000 / n).max(50);

        let t0 = Instant::now();
        for _ in 0..iters {
            plan64
                .forward_with_stack(black_box(&mut buf64), MemStack::new(&mut mem64))
                .unwrap();
        }
        let us64 = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let plan32 = FftPlan::<f32>::new(n).unwrap();
        let mut buf32: Vec<Complex32> = (0..n)
            .map(|i| Complex32::new((i as f32 * 0.1).sin(), 0.0))
            .collect();
        let mut mem32 = MemBuffer::new(plan32.scratch_req());

        let t1 = Instant::now();
        for _ in 0..iters {
            plan32
                .forward_with_stack(black_box(&mut buf32), MemStack::new(&mut mem32))
                .unwrap();
        }
        let us32 = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        println!("N={n:<6} CPU f64: {us64:7.2} us | CPU f32: {us32:7.2} us");
    }

    if MetalContext::global().is_some() {
        let batch = 256;
        let n = 1024;
        let gpu = MetalFftPlan::<f32>::new(n).unwrap();
        let ctx = MetalContext::global().unwrap();

        let mut shared = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
        let sb = gpu.scratch_bytes(batch);
        let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());

        // Warm up
        gpu.process_shared(
            &mut shared,
            scratch.as_mut(),
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();

        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            gpu.process_shared(
                &mut shared,
                scratch.as_mut(),
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        }
        let us_gpu = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        println!(
            "Metal FP32 batch={batch}x{n}: {us_gpu:7.2} us ({:.2} us/FFT)",
            us_gpu / (batch as f64)
        );
    }

    if let Some(ctx) = HipContext::global() {
        println!(
            "\nHIP GPU: {} ({}, fp64_pref={:?})",
            ctx.device_name(),
            ctx.base_arch(),
            ctx.fp64_preference()
        );
        let mut ws = HipWorkspace::with_context(ctx).unwrap();
        let flight = ctx.create_flight().unwrap();

        for &(batch, n) in &[(1024usize, 1024usize), (256, 4096), (64, 16384)] {
            // CPU batched reference (single-thread Zen 5)
            let cpu64 = FftPlan::<f64>::new(n).unwrap();
            let mut cbuf64 = vec![Complex64::new(0.25, -0.5); batch * n];
            let mut cmem64 = MemBuffer::new(cpu64.scratch_req());
            let t_cpu64 = Instant::now();
            for b in 0..batch {
                cpu64
                    .forward_with_stack(
                        black_box(&mut cbuf64[b * n..(b + 1) * n]),
                        MemStack::new(&mut cmem64),
                    )
                    .unwrap();
            }
            let us_cpu64 = t_cpu64.elapsed().as_secs_f64() * 1e6;

            // HIP f32 (device-resident & end-to-end host pinned)
            let gpu32 = HipFftPlan::<f32>::new(n).unwrap();
            let mut hbuf32 = vec![Complex32::new(0.25, -0.5); batch * n];
            let mut dev32 = ctx.alloc_device_bytes(batch * n * 8).unwrap();
            let sb32 = gpu32.scratch_bytes(batch);
            let mut scr32 = (sb32 > 0).then(|| ctx.alloc_device_bytes(sb32).unwrap());
            gpu32.forward_batch_with(&mut hbuf32, &mut ws).unwrap();
            gpu32
                .process_device(
                    &mut dev32,
                    scr32.as_mut(),
                    batch,
                    Direction::Forward,
                    Normalization::Unnormalized,
                    &flight,
                )
                .unwrap();

            let iters = 20;
            let t_d32 = Instant::now();
            for _ in 0..iters {
                gpu32
                    .process_device(
                        &mut dev32,
                        scr32.as_mut(),
                        batch,
                        Direction::Forward,
                        Normalization::Unnormalized,
                        &flight,
                    )
                    .unwrap();
            }
            let us_dev32 = t_d32.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let t_h32 = Instant::now();
            for _ in 0..iters {
                gpu32
                    .forward_batch_with(black_box(&mut hbuf32), &mut ws)
                    .unwrap();
            }
            let us_host32 = t_h32.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // HIP f64 (ds_float2 on RDNA 4, native FP64 on CDNA)
            let gpu64 = HipFftPlan::<f64>::new(n).unwrap();
            let mut hbuf64 = vec![Complex64::new(0.25, -0.5); batch * n];
            let mut dev64 = ctx.alloc_device_bytes(batch * n * 16).unwrap();
            let sb64 = gpu64.scratch_bytes(batch);
            let mut scr64 = (sb64 > 0).then(|| ctx.alloc_device_bytes(sb64).unwrap());
            gpu64.forward_batch_with(&mut hbuf64, &mut ws).unwrap();
            gpu64
                .process_device(
                    &mut dev64,
                    scr64.as_mut(),
                    batch,
                    Direction::Forward,
                    Normalization::Unnormalized,
                    &flight,
                )
                .unwrap();

            let t_d64 = Instant::now();
            for _ in 0..iters {
                gpu64
                    .process_device(
                        &mut dev64,
                        scr64.as_mut(),
                        batch,
                        Direction::Forward,
                        Normalization::Unnormalized,
                        &flight,
                    )
                    .unwrap();
            }
            let us_dev64 = t_d64.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let t_h64 = Instant::now();
            for _ in 0..iters {
                gpu64
                    .forward_batch_with(black_box(&mut hbuf64), &mut ws)
                    .unwrap();
            }
            let us_host64 = t_h64.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            println!(
                "batch={batch:<4}x{n:<5} | CPU f64: {us_cpu64:8.1} us | HIP f32 dev: {us_dev32:7.1} us (e2e: {us_host32:7.1} us) | HIP ds64 dev: {us_dev64:7.1} us (e2e: {us_host64:7.1} us)"
            );
        }
    }
}
