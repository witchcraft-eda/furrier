//! End-to-end multi-worker distributed 3D Slab & Pencil FFT and RFFT verification (`FR24`)
//! running over live `cauldrun-cluster` loopback TCP workers and comparing bit-for-bit tolerances
//! (`< 1e-12` in `f64`) against single-node `AutoFftPlan3D` / `RfftPlan3D`.

#![cfg(feature = "distributed")]

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use cauldrun_cluster::ClusterCancelToken;
use furrier::auto::{AutoFftPlan3D, SpectralEngine};
use furrier::distributed::{
    DistributedFftConfig, DistributedFftPlan3D, DistributedFftWorker, DistributedRfftPlan3D,
};
use furrier::{Complex32, Complex64, Direction, RfftPlan3D};

fn loopback_ephemeral() -> SocketAddr {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
}

#[test]
fn distributed_3d_pencil_and_slab_fft_match_auto_fft_3d_sub_1e12() {
    // Spawn 3 live distributed FFT worker nodes over loopback TCP.
    let w1 = DistributedFftWorker::bind(loopback_ephemeral(), "furrier-node-1").unwrap();
    let w2 = DistributedFftWorker::bind(loopback_ephemeral(), "furrier-node-2").unwrap();
    let w3 = DistributedFftWorker::bind(loopback_ephemeral(), "furrier-node-3").unwrap();
    let addrs = [w1.local_addr(), w2.local_addr(), w3.local_addr()];

    let (nx, ny, nz) = (12_usize, 10_usize, 14_usize);
    let total = nx * ny * nz;

    let original: Vec<Complex64> = (0..total)
        .map(|i| {
            let x = (i as f64) * 0.137;
            Complex64::new(
                x.sin() + 0.3 * (2.7 * x).cos(),
                (1.9 * x).cos() - 0.2 * x.sin(),
            )
        })
        .collect();

    // Single-node ground-truth oracle via `AutoFftPlan3D`.
    let engine = SpectralEngine::new();
    let single_plan = AutoFftPlan3D::<f64>::new(nx, ny, nz, &engine).unwrap();
    let mut expected_fwd = original.clone();
    single_plan.forward_in_place(&mut expected_fwd).unwrap();

    // 1. Distributed 2D Pencil decomposition (2 x 2 = 4 chunks per phase across 3 workers).
    let pencil_plan = DistributedFftPlan3D::<f64>::connect(
        nx,
        ny,
        nz,
        &addrs,
        DistributedFftConfig::pencil(2, 2),
    )
    .unwrap();
    assert_eq!(pencil_plan.live_worker_count(), 3);

    let mut pencil_buf = original.clone();
    let fwd_stats = pencil_plan.forward(&mut pencil_buf).unwrap();
    assert_eq!(fwd_stats.phases, 3);
    assert_eq!(fwd_stats.worker_count, 3);
    assert!(fwd_stats.total_chunks >= 12);

    let max_pencil_err = pencil_buf
        .iter()
        .zip(expected_fwd.iter())
        .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    let ref_norm = expected_fwd
        .iter()
        .map(|c| c.norm_sqr())
        .sum::<f64>()
        .sqrt();
    let rel_pencil_err = max_pencil_err / (ref_norm / (total as f64).sqrt());

    assert!(
        max_pencil_err < 1e-12 && rel_pencil_err < 1e-13,
        "distributed 3D pencil FFT mismatch vs AutoFftPlan3D: max={max_pencil_err:.3e}, rel={rel_pencil_err:.3e}"
    );

    // Inverse normalized round-trip via pencil plan.
    let inv_stats = pencil_plan.inverse_normalized(&mut pencil_buf).unwrap();
    assert_eq!(inv_stats.phases, 3);
    let rt_err = pencil_buf
        .iter()
        .zip(original.iter())
        .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        rt_err < 1e-12,
        "distributed 3D pencil round-trip error {rt_err:.3e} >= 1e-12"
    );

    // Warm-cache second call on pencil_plan validates worker LRU plan cache hits + unnormalized inverse.
    let mut pencil_buf2 = original.clone();
    let _ = pencil_plan.forward(&mut pencil_buf2).unwrap();
    let warm_err = pencil_buf2
        .iter()
        .zip(expected_fwd.iter())
        .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        warm_err < 1e-12,
        "warm worker cache pencil err={warm_err:.3e}"
    );

    let _ = pencil_plan.inverse(&mut pencil_buf2).unwrap();
    let scale = total as f64;
    let unnorm_err = pencil_buf2
        .iter()
        .zip(original.iter())
        .map(|(a, b)| (*a - *b * scale).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        unnorm_err / scale < 1e-12,
        "unnormalized distributed inverse error {:.3e}",
        unnorm_err / scale
    );

    // 2. Distributed 1D Z-Slab decomposition (3 slabs across 3 workers).
    let slab_plan =
        DistributedFftPlan3D::<f64>::connect(nx, ny, nz, &addrs, DistributedFftConfig::slab(3))
            .unwrap();

    let mut slab_buf = original.clone();
    let slab_stats = slab_plan.forward(&mut slab_buf).unwrap();
    assert_eq!(slab_stats.phases, 2);
    assert_eq!(slab_stats.total_chunks, 6);

    let max_slab_err = slab_buf
        .iter()
        .zip(expected_fwd.iter())
        .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        max_slab_err < 1e-12,
        "distributed 3D slab FFT mismatch vs AutoFftPlan3D: max={max_slab_err:.3e}"
    );

    // 3. Distributed `f32` pencil parity against `AutoFftPlan3D<f32>` (exercises GPU/Metal auto
    // path on workers when available!).
    let orig_f32: Vec<Complex32> = original
        .iter()
        .map(|c| Complex32::new(c.re as f32, c.im as f32))
        .collect();
    let single_f32 = AutoFftPlan3D::<f32>::new(nx, ny, nz, &engine).unwrap();
    let mut ref_f32 = orig_f32.clone();
    single_f32.forward_in_place(&mut ref_f32).unwrap();

    let dist_f32 = DistributedFftPlan3D::<f32>::connect(
        nx,
        ny,
        nz,
        &addrs,
        DistributedFftConfig::pencil(2, 2),
    )
    .unwrap();
    let mut buf_f32 = orig_f32.clone();
    let _ = dist_f32.forward(&mut buf_f32).unwrap();
    let err_f32 = buf_f32
        .iter()
        .zip(ref_f32.iter())
        .map(|(a, b)| {
            let dr = (a.re - b.re) as f64;
            let di = (a.im - b.im) as f64;
            (dr * dr + di * di).sqrt()
        })
        .fold(0.0_f64, f64::max);
    let norm_f32 = ref_f32
        .iter()
        .map(|c| (c.re as f64).powi(2) + (c.im as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(
        err_f32 / norm_f32 < 1e-5,
        "distributed 3D f32 pencil rel error {:.3e}",
        err_f32 / norm_f32
    );

    // 4. Distributed 3D RFFT (`DistributedRfftPlan3D<f64>`) parity against single-node `RfftPlan3D`.
    let real_input: Vec<f64> = (0..total)
        .map(|i| ((i as f64) * 0.213).sin() + 0.4 * ((i as f64) * 0.77).cos())
        .collect();
    let rfft_ref_plan = RfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
    let ref_spec = rfft_ref_plan.forward(&real_input).unwrap();

    let dist_rfft =
        DistributedRfftPlan3D::<f64>::connect(nx, ny, nz, &addrs, DistributedFftConfig::slab(3))
            .unwrap();
    let mut dist_spec = vec![Complex64::new(0.0, 0.0); nx * ny * dist_rfft.spectrum_nz()];
    let rfft_stats = dist_rfft.forward(&real_input, &mut dist_spec).unwrap();
    assert_eq!(rfft_stats.phases, 2);

    let rfft_err = dist_spec
        .iter()
        .zip(ref_spec.iter())
        .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        rfft_err < 1e-12,
        "distributed 3D RFFT mismatch vs RfftPlan3D: {rfft_err:.3e}"
    );

    let mut recon_real = vec![0.0_f64; total];
    let _ = dist_rfft
        .inverse_normalized(&dist_spec, &mut recon_real)
        .unwrap();
    let irfft_err = recon_real
        .iter()
        .zip(real_input.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        irfft_err < 1e-12,
        "distributed 3D IRFFT round-trip error: {irfft_err:.3e}"
    );

    // Warm-cache second call + f32 distributed RFFT round-trip.
    let real_f32: Vec<f32> = real_input.iter().map(|&v| v as f32).collect();
    let dist_rfft_f32 =
        DistributedRfftPlan3D::<f32>::connect(nx, ny, nz, &addrs, DistributedFftConfig::slab(3))
            .unwrap();
    let mut spec_f32 = vec![Complex32::new(0.0, 0.0); nx * ny * dist_rfft_f32.spectrum_nz()];
    let mut recon_f32 = vec![0.0_f32; total];
    let _ = dist_rfft_f32.forward(&real_f32, &mut spec_f32).unwrap();
    let _ = dist_rfft_f32
        .inverse_normalized(&spec_f32, &mut recon_f32)
        .unwrap();
    let rfft_f32_err = recon_f32
        .iter()
        .zip(real_f32.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        rfft_f32_err < 1e-4,
        "distributed 3D f32 RFFT round-trip error: {rfft_f32_err:.3e}"
    );
    drop(dist_rfft_f32);

    // 5. DistributedRfftPlan3D validates decomposition parameters and preserves Error::source().
    let bad_rfft =
        DistributedRfftPlan3D::<f64>::connect(nx, ny, nz, &addrs, DistributedFftConfig::slab(0));
    let bad_err = bad_rfft.err().expect("slab(0) must be rejected");
    assert!(std::error::Error::source(&bad_err).is_some());
    assert!(
        DistributedRfftPlan3D::<f64>::connect(
            nx,
            ny,
            nz,
            &addrs,
            DistributedFftConfig::pencil(0, 2)
        )
        .is_err()
    );

    // 6. Cooperative pre-cancellation returns error cleanly without hanging.
    let cancel = ClusterCancelToken::new();
    cancel.cancel();
    let mut cancel_buf = original;
    assert!(
        pencil_plan
            .process_with_cancel(&mut cancel_buf, Direction::Forward, false, &cancel)
            .is_err()
    );

    drop(pencil_plan);
    drop(slab_plan);
    drop(dist_f32);
    drop(dist_rfft);
    w1.shutdown();
    w2.shutdown();
    w3.shutdown();
}

#[test]
fn distributed_3d_pull_coordinator_workload_affinity_and_peer_hardware_summary() {
    use std::sync::Arc;
    use std::time::Duration;

    use cauldrun_cluster::{AttestedClaims, TrustRoot};
    use furrier::distributed::{
        ClusterRoutingOptions, PeerHardwareSummary, PoliteWorkstationConfig, PullCoordinator,
        WorkloadAffinity,
    };

    // 1. Verify direct workers advertise live PeerHardwareSummary telemetry.
    let direct_w = DistributedFftWorker::bind(loopback_ephemeral(), "local-direct").unwrap();
    let direct_plan = DistributedFftPlan3D::<f64>::connect(
        8,
        8,
        8,
        &[direct_w.local_addr()],
        DistributedFftConfig::pencil(1, 1),
    )
    .unwrap();
    let summaries = direct_plan.worker_hardware_summaries();
    assert_eq!(summaries.len(), 1);
    let local_summary = summaries[0]
        .as_ref()
        .expect("DistributedFftWorker must publish PeerHardwareSummary");
    assert!(local_summary.stream_triad_gbps > 0.0);
    assert!(local_summary.simd_peak_gflops > 0.0);
    drop(direct_plan);
    direct_w.shutdown();

    // 2. Spin up a TLS 1.3 mTLS PullCoordinator with two heterogeneous attested PullWorkers:
    //    - Peer A: Apple Silicon UMA + MetalGpu + Sme2Matrix + 540 GB/s STREAM triad
    //    - Peer B: Zen 5 AVX-512 + discrete RX 9070 XT HipGpu + 110 GB/s STREAM triad
    let trust_root = TrustRoot::generate().unwrap();
    let coordinator =
        Arc::new(PullCoordinator::bind(loopback_ephemeral(), trust_root.clone()).unwrap());
    let coord_addr = coordinator.local_addr();

    let claims_apple = AttestedClaims::personal("apple-m6-max");
    let claims_zen5 = AttestedClaims::personal("zen5-rx9070xt");
    let id_apple = trust_root.issue_worker_cert(claims_apple).unwrap();
    let id_zen5 = trust_root.issue_worker_cert(claims_zen5).unwrap();

    let summary_apple = PeerHardwareSummary {
        simd_peak_gflops: 260.0,
        matrix_peak_gflops: 1_400.0,
        stream_triad_gbps: 540.0,
        gpu_is_uma: true,
        has_sme2: true,
        has_avx512: false,
        has_metal: true,
        has_hip: false,
        gpu_name: "Apple M6 Max".into(),
    };

    let summary_zen5 = PeerHardwareSummary {
        simd_peak_gflops: 920.0,
        matrix_peak_gflops: 460.0,
        stream_triad_gbps: 110.0,
        gpu_is_uma: false,
        has_sme2: false,
        has_avx512: true,
        has_metal: false,
        has_hip: true,
        gpu_name: "AMD Radeon RX 9070 XT".into(),
    };

    let w_apple = DistributedFftWorker::connect_pull(
        coord_addr,
        id_apple,
        "apple-m6-max",
        Some(summary_apple.clone()),
        PoliteWorkstationConfig::default(),
    )
    .unwrap();
    let w_zen5 = DistributedFftWorker::connect_pull(
        coord_addr,
        id_zen5,
        "zen5-rx9070xt",
        Some(summary_zen5.clone()),
        PoliteWorkstationConfig::default(),
    )
    .unwrap();

    assert!(
        coordinator.wait_for_workers(2, Duration::from_secs(5)),
        "both heterogeneous TLS 1.3 mTLS PullWorkers must register"
    );

    let (nx, ny, nz) = (8_usize, 10_usize, 12_usize);
    let total = nx * ny * nz;
    let original: Vec<Complex64> = (0..total)
        .map(|i| {
            let x = (i as f64) * 0.19;
            Complex64::new(x.sin() + 0.2 * (2.1 * x).cos(), (1.3 * x).cos())
        })
        .collect();

    let engine = SpectralEngine::new();
    let ref_plan = AutoFftPlan3D::<f64>::new(nx, ny, nz, &engine).unwrap();
    let mut expected_fwd = original.clone();
    ref_plan.forward_in_place(&mut expected_fwd).unwrap();

    // Exercise every heterogeneous WorkloadAffinity variant over live TLS 1.3 mTLS PullCoordinator.
    for affinity in [
        WorkloadAffinity::MetalGpu,
        WorkloadAffinity::HipGpu,
        WorkloadAffinity::Sme2Matrix,
        WorkloadAffinity::Avx512Simd,
        WorkloadAffinity::MemoryBandwidth,
    ] {
        let cfg = DistributedFftConfig::pencil(2, 2)
            .with_routing(ClusterRoutingOptions::default().with_affinity(affinity));
        let plan = DistributedFftPlan3D::<f64>::with_pull_coordinator(
            nx,
            ny,
            nz,
            Arc::clone(&coordinator),
            Vec::new(),
            cfg,
        )
        .unwrap();
        assert_eq!(plan.routing().workload_affinity, affinity);
        assert_eq!(plan.live_worker_count(), 2);

        let peer_summaries = plan.worker_hardware_summaries();
        assert!(
            peer_summaries
                .iter()
                .any(|s| s.as_ref() == Some(&summary_apple))
        );
        assert!(
            peer_summaries
                .iter()
                .any(|s| s.as_ref() == Some(&summary_zen5))
        );

        let mut buf = original.clone();
        let stats = plan.forward(&mut buf).unwrap();
        assert_eq!(stats.phases, 3);
        assert_eq!(stats.worker_count, 2);

        let max_err = buf
            .iter()
            .zip(expected_fwd.iter())
            .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-12,
            "PullCoordinator 3D pencil FFT ({affinity:?}) mismatch: {max_err:.3e}"
        );
    }

    // 3D RFFT over PullCoordinator with MemoryBandwidth affinity.
    let real_in: Vec<f64> = original.iter().map(|z| z.re).collect();
    let rfft_ref = RfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
    let want_spec = rfft_ref.forward(&real_in).unwrap();

    let rfft_cfg = DistributedFftConfig::slab(2).with_workload_affinity(
        DistributedFftConfig::recommended_workload_affinity::<f64>(32, 32, 32, true),
    );
    assert_eq!(
        rfft_cfg.routing.workload_affinity,
        WorkloadAffinity::MemoryBandwidth
    );

    let dist_rfft = DistributedRfftPlan3D::<f64>::with_pull_coordinator(
        nx,
        ny,
        nz,
        Arc::clone(&coordinator),
        Vec::new(),
        rfft_cfg,
    )
    .unwrap();
    let mut got_spec = vec![Complex64::new(0.0, 0.0); nx * ny * dist_rfft.spectrum_nz()];
    let _ = dist_rfft.forward(&real_in, &mut got_spec).unwrap();

    let rfft_err = got_spec
        .iter()
        .zip(want_spec.iter())
        .map(|(a, b)| (*a - *b).norm_sqr().sqrt())
        .fold(0.0_f64, f64::max);
    assert!(
        rfft_err < 1e-12,
        "PullCoordinator 3D RFFT mismatch: {rfft_err:.3e}"
    );

    drop(dist_rfft);
    w_apple.shutdown();
    w_zen5.shutdown();
    drop(coordinator);
}
