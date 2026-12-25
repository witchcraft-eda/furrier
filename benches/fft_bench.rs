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
}
