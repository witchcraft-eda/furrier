//! Live `MTL_DEBUG_LAYER=1` tests for `cauldrun 0.4.0` `CR32` Metal upgrades
//! (`MetalQueueKind`, `MetalDispatchReceipt::hardware_gpu_elapsed_ns()`,
//! `MetalComputeGraph::execute_repeat` / `execute_repeat_with_priority`) and `HardwareWisdom`
//! UMA vs. discrete GPU crossover derivation.

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use cauldrun_scheduler::{
    HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr, WorkScheduler,
};
use furrier_core::{Complex32, Direction, Normalization};
use furrier_metal::{
    JobPriority, MetalContext, MetalFftGraph, MetalFftPlan, MetalQueueKind, MetalWorkspace,
    calibrate_metal_hardware_wisdom, metal_crossover_from_wisdom,
};

static TMP_NONCE: AtomicU64 = AtomicU64::new(1);

fn require_metal() -> Option<&'static MetalContext> {
    if let Some(ctx) = MetalContext::global() {
        return Some(ctx);
    }

    if std::env::var_os("FURRIER_REQUIRE_METAL").is_some() {
        panic!("FURRIER_REQUIRE_METAL is set, but MetalContext::global() returned None");
    }

    None
}

#[test]
fn metal_hardware_wisdom_uma_vs_discrete_crossover() {
    let base_fp = HostFingerprint {
        schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
        arch: WisdomStr::from_str_truncating("aarch64"),
        cpu_cores: 12,
        fast_cores: 8,
        l1d_bytes: 131_072,
        l2_bytes: 16_777_216,
        l3_slc_bytes: 33_554_432,
        has_sme2: true,
        has_avx512: false,
        gpu_name: WisdomStr::from_str_truncating("Apple M6 Pro"),
        gpu_is_uma: true,
    };

    let uma_wisdom = HardwareWisdom {
        fingerprint: base_fp,
        stream_triad_gbps: 270.0,
        l2_bandwidth_gbps: 800.0,
        slc_bandwidth_gbps: 400.0,
        l2_knee_bytes: 16_777_216,
        slc_knee_bytes: 33_554_432,
        scalar_gflops: 42.0,
        simd_peak_gflops: 220.0,
        matrix_peak_gflops: 900.0,
        dispatch_overhead_ns: 800,
        calibration_elapsed_ms: 90,
        par_min_grain_ns: 3_200,
        det_reduce_leaf_len: 1_024,
        gpu_crossover_flops: 4_000_000,
        gpu_crossover_bytes: 3_000_000,
        sparse_direct_to_supernodal_nnz: 16_384,
        cpu_gpu_split_ratio: 0.35,
        sustained_thermal_concurrency: 8,
    };

    let mut discrete_wisdom = uma_wisdom;
    discrete_wisdom.fingerprint.gpu_is_uma = false;
    discrete_wisdom.gpu_crossover_flops = 24_000_000;
    discrete_wisdom.gpu_crossover_bytes = 24_000_000;

    let (uma_f32, uma_f64) = metal_crossover_from_wisdom(&uma_wisdom);
    let (disc_f32, disc_f64) = metal_crossover_from_wisdom(&discrete_wisdom);

    assert!((4_096..=49_152).contains(&uma_f32));
    assert!(uma_f64 >= 32_768);
    assert!(disc_f32 > uma_f32);
    assert!(disc_f64 > uma_f64);

    let pid = std::process::id();
    let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("furrier-metal-hw-{pid}-{nonce}.json"));
    let live = calibrate_metal_hardware_wisdom(WorkScheduler::global(), Some(&path));

    assert!(live.stream_triad_gbps > 0.0);
    if let Some(ctx) = MetalContext::global() {
        assert_eq!(live.fingerprint.gpu_name.as_str(), ctx.device_name());
        assert_eq!(live.fingerprint.gpu_is_uma, ctx.has_unified_memory());
    }

    let _ = fs::remove_file(&path);
}

#[test]
fn metal_cr32_queue_kind_hardware_timing_and_execute_repeat() {
    let Some(ctx) = require_metal() else {
        return;
    };

    let n = 1024usize;
    let batch = 32usize;
    let total = n * batch;

    let plan = MetalFftPlan::<f32>::new(n).unwrap();
    let orig: Vec<Complex32> = (0..total)
        .map(|i| {
            let t = (i as f32) * 0.031;
            Complex32::new(t.sin() + 0.25 * (3.0 * t).cos(), (1.7 * t).cos())
        })
        .collect();

    // 1. Priority-aware MetalQueueKind on MetalWorkspace + hardware_gpu_elapsed_ns().
    for queue_kind in [MetalQueueKind::Interactive, MetalQueueKind::Batch] {
        let mut ws = MetalWorkspace::with_context(ctx).with_queue_kind(queue_kind);
        assert_eq!(ws.queue_kind(), Some(queue_kind));

        let mut buf = orig.clone();
        plan.process_batch_with(
            &mut buf,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut ws,
        )
        .unwrap();
        let fwd_ns = ws
            .last_gpu_elapsed_ns()
            .expect("Metal GPU FFT must report hardware_gpu_elapsed_ns()");
        assert!(fwd_ns > 0, "hardware_gpu_elapsed_ns() must be > 0");

        plan.process_batch_with(
            &mut buf,
            Direction::Inverse,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();
        let inv_ns = ws
            .last_gpu_elapsed_ns()
            .expect("Metal GPU IFFT must report hardware_gpu_elapsed_ns()");
        assert!(inv_ns > 0);

        let max_err = buf
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "queue_kind={queue_kind:?} round-trip error {max_err:.3e}"
        );
    }

    // 2. Direct process_shared_on_queue on both Interactive and Batch queues.
    let mut shared = ctx.alloc_shared::<[f32; 2]>(total).unwrap();
    for (slot, z) in shared
        .as_mut_slice::<[f32; 2]>(total)
        .iter_mut()
        .zip(orig.iter())
    {
        *slot = [z.re, z.im];
    }

    let r_fwd = plan
        .process_shared_on_queue(
            &mut shared,
            None,
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            MetalQueueKind::Interactive,
        )
        .unwrap();
    assert!(r_fwd.hardware_gpu_elapsed_ns().unwrap_or(0) > 0);

    let r_inv = plan
        .process_shared_on_queue(
            &mut shared,
            None,
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            MetalQueueKind::Batch,
        )
        .unwrap();
    assert!(r_inv.hardware_gpu_elapsed_ns().unwrap_or(0) > 0);

    for (raw, want) in shared.as_slice::<[f32; 2]>(total).iter().zip(orig.iter()) {
        assert!((raw[0] - want.re).abs() < 1e-4 && (raw[1] - want.im).abs() < 1e-4);
    }

    // 3. Single-command-buffer `execute_repeat` and `execute_repeat_with_priority` on
    //    PreparedMetalGraph & MetalFftGraph (6 consecutive Forward -> Inverse-Normalized passes
    //    separated by GPU compute barriers with zero mid-loop CPU submits).
    let mut graph = MetalFftGraph::with_context(ctx);
    plan.encode_shared(
        &shared,
        None,
        batch,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut graph,
    )
    .unwrap();
    plan.encode_shared(
        &shared,
        None,
        batch,
        Direction::Inverse,
        Normalization::Normalized,
        &mut graph,
    )
    .unwrap();

    let prepared = graph.prepare().unwrap();
    assert!(prepared.uses_indirect_command_buffer());

    // Zero iterations is a clean no-op returning default receipt.
    // SAFETY: No CPU slice borrows `shared` during GPU execution.
    let zero_receipt = unsafe { prepared.execute_repeat(0).unwrap() };
    assert_eq!(zero_receipt.wall_elapsed_us, 0);

    // SAFETY: No CPU slice borrows `shared` during GPU execution.
    let repeat_interactive = unsafe {
        prepared
            .execute_repeat_with_priority(6, JobPriority::Interactive)
            .unwrap()
    };
    assert!(
        repeat_interactive.hardware_gpu_elapsed_ns().unwrap_or(0) > 0,
        "execute_repeat_with_priority must report positive hardware_gpu_elapsed_ns()"
    );

    // SAFETY: No CPU slice borrows `shared` during GPU execution.
    let queue_receipt = unsafe { prepared.execute_on_queue(MetalQueueKind::Batch).unwrap() };
    assert!(queue_receipt.hardware_gpu_elapsed_ns().unwrap_or(0) > 0);

    // Also test MetalFftGraph::execute_repeat_with_workspace.
    let mut ws_rep = MetalWorkspace::with_context(ctx).with_queue_kind(MetalQueueKind::Interactive);
    // SAFETY: No CPU slice borrows `shared` during GPU execution.
    let ws_receipt = unsafe { graph.execute_repeat_with_workspace(4, &mut ws_rep).unwrap() };
    assert!(ws_receipt.hardware_gpu_elapsed_ns().unwrap_or(0) > 0);
    assert_eq!(ws_rep.last_receipt(), Some(ws_receipt));

    // After 11 total Forward -> Inverse-Normalized round-trips on the GPU, signal must match orig!
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for (raw, want) in shared.as_slice::<[f32; 2]>(total).iter().zip(orig.iter()) {
        let dr = f64::from(raw[0] - want.re);
        let di = f64::from(raw[1] - want.im);
        err2 += dr * dr + di * di;
        ref2 += f64::from(want.re).powi(2) + f64::from(want.im).powi(2);
    }
    let rel_err = (err2 / ref2.max(1e-30)).sqrt();
    assert!(
        rel_err < 1e-4,
        "11 iterative GPU FFT round-trips via execute_repeat diverged: rel_err={rel_err:.3e}"
    );
}
