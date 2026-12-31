//! Unit tests for `plan1d` pass recording and transient aliasing soundness.

use super::params::{InlineBindings, PassBufferBinding, SUB_BUFFER_ALIGN};
use super::recorder::PassRecorder;

#[test]
fn inline_bindings_and_transient_aliasing_soundness() {
    let mut rec = PassRecorder::new();

    // Empty InlineBindings (len = 0)
    let b0 = InlineBindings::from_slice(&[]);
    assert!(b0.as_slice().is_empty());

    // Allocate 4 transient buffers with distinct liveness intervals:
    // t0: passes [0, 1] (512 B)
    // t1: passes [1, 2] (768 B) — overlaps t0
    // t2: passes [2, 3] (512 B) — disjoint from t0, should alias t0's slot!
    // t3: unused — omitted from memory plan
    let t0 = rec.alloc_transient(400).unwrap();
    let t1 = rec.alloc_transient(600).unwrap();
    let t2 = rec.alloc_transient(450).unwrap();
    let t3 = rec.alloc_transient(1024).unwrap();

    let p0 = InlineBindings::from_slice(&[PassBufferBinding::new(0, t0)]);
    assert_eq!(p0.as_slice().len(), 1);
    rec.record_liveness(0, p0.as_slice());

    let p1 = InlineBindings::from_slice(&[
        PassBufferBinding::new(0, t0),
        PassBufferBinding::with_offset(1, t1, 64),
    ]);
    assert_eq!(p1.as_slice().len(), 2);
    rec.record_liveness(1, p1.as_slice());

    let p2 =
        InlineBindings::from_slice(&[PassBufferBinding::new(0, t1), PassBufferBinding::new(1, t2)]);
    assert_eq!(p2.as_slice().len(), 2);
    rec.record_liveness(2, p2.as_slice());

    let p3 = InlineBindings::from_slice(&[
        PassBufferBinding::new(0, t2),
        PassBufferBinding::new(1, t2),
        PassBufferBinding::new(2, t2),
        PassBufferBinding::new(3, t2),
        PassBufferBinding::new(4, t2),
        PassBufferBinding::new(5, t2),
    ]);
    assert_eq!(p3.as_slice().len(), 6);
    rec.record_liveness(3, p3.as_slice());

    let plan = rec.transient_memory_plan();

    assert!(plan.offset_of(t3).is_none());
    assert_eq!(plan.offset_of(t0), Some(0));
    assert_eq!(plan.offset_of(t2), Some(0));
    assert!(plan.offset_of(t1).unwrap() >= 512);
    assert_eq!(plan.offset_of(t1).unwrap() % SUB_BUFFER_ALIGN, 0);
    assert_eq!(plan.savings_bytes(), 512);
    assert_eq!(
        plan.peak_bytes() + plan.savings_bytes(),
        plan.unaliased_bytes()
    );
}

#[test]
#[ignore = "manual live-Metal GPU timing benchmark for power-of-two SRAM FFT stages"]
fn bench_metal_sram_high_radix_f32() {
    use furrier_core::{Direction, Normalization};

    use crate::{MetalContext, MetalFftGraph, MetalFftPlan};

    let Some(ctx) = MetalContext::global() else {
        return;
    };

    for &(n, batch) in &[
        (256usize, 8192usize),
        (1024, 4096),
        (2048, 2048),
        (4096, 1024),
    ] {
        let plan = MetalFftPlan::<f32>::new(n).unwrap();
        let mut buf = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
        for (i, slot) in buf
            .as_mut_slice::<[f32; 2]>(batch * n)
            .iter_mut()
            .enumerate()
        {
            *slot = [((i % 29) as f32) * 0.03, ((i % 13) as f32) * -0.02];
        }

        let mut graph = MetalFftGraph::with_context(ctx);
        plan.encode_shared(
            &buf,
            None,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
        let prepared = graph.prepare().unwrap();

        // Warmup
        for _ in 0..5 {
            // SAFETY: exclusive GPU access to `buf`.
            unsafe { prepared.execute().unwrap() };
        }

        let mut samples = [0.0_f64; 9];
        for s in &mut samples {
            // SAFETY: exclusive GPU access to `buf`.
            let rec = unsafe { prepared.execute_repeat(8).unwrap() };
            let total_us = rec
                .hardware_gpu_elapsed_ns()
                .map_or(rec.effective_elapsed_us() as f64, |ns| (ns as f64) * 1e-3);
            *s = total_us / 8.0;
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        let us = samples[4];
        let gflops = (5.0 * (n as f64) * (n as f64).log2() * (batch as f64)) / (us * 1e3);
        let gb_s = (2.0 * (batch * n * 8) as f64) / (us * 1e3);

        eprintln!(
            "Metal FP32 N={n:<5} batch={batch:<5} | median_gpu={us:7.2} us | {gflops:7.1} GFLOP/s | {gb_s:6.1} GB/s"
        );
    }
}
