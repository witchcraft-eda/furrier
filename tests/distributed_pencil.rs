//! End-to-end FR27 verification for distributed-ownership peer-to-peer overlapped 2D/3D Pencil
//! FFT ([`DistributedPencilGrid`], [`PencilTopology`], [`LocalPeerMesh`], and
//! `cauldrun-cluster` [`ClusterPeerEndpoint`] / [`ClusterPeerTransport`]).

#![cfg(feature = "distributed")]

use std::thread;

use furrier::distributed::{
    DistributedPencilGrid, PencilAxis, PencilConfig, PencilTopology, execute_local_pencil_fft,
};
use furrier::{Complex32, Complex64, Direction, FftPlan2D, FftPlan3D};

fn synthetic_3d(gx: usize, gy: usize, gz: usize, ny: usize, nz: usize) -> Complex64 {
    let idx = (gx * ny + gy) * nz + gz;
    let t = (idx as f64) * 0.137_19;

    Complex64::new(
        t.sin() + 0.35 * (2.3 * t + 0.4).cos(),
        (1.7 * t - 0.2).cos() - 0.25 * (0.9 * t).sin(),
    )
}

fn verify_3d_grid_f64(nx: usize, ny: usize, nz: usize, px: usize, py: usize, micro_batches: usize) {
    let topo = PencilTopology::new_3d(nx, ny, nz, px, py).unwrap();
    let cfg = PencilConfig::new(micro_batches);
    let num_ranks = topo.num_ranks();

    // Build ground-truth single-node 3D FFT reference.
    let mut ref_grid = Vec::with_capacity(nx * ny * nz);
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                ref_grid.push(synthetic_3d(x, y, z, ny, nz));
            }
        }
    }
    let ref_orig = ref_grid.clone();
    let ref_plan = FftPlan3D::<f64>::new(nx, ny, nz).unwrap();
    ref_plan.forward_in_place(&mut ref_grid).unwrap();

    // Construct purely rank-local shards (never passing full grid to any rank).
    let max_allowed_shard = nx.div_ceil(px) * ny.div_ceil(py) * nz;
    let max_allowed_any = max_allowed_shard
        .max(nx.div_ceil(px) * ny * nz.div_ceil(py))
        .max(nx * ny.div_ceil(px) * nz.div_ceil(py));

    let mut shards: Vec<DistributedPencilGrid<f64>> = (0..num_ranks)
        .map(|rank| {
            let g = DistributedPencilGrid::<f64>::from_fn(topo, rank, cfg, |gx, gy, gz| {
                synthetic_3d(gx, gy, gz, ny, nz)
            })
            .unwrap();

            assert!(
                g.local_len() <= max_allowed_shard,
                "rank {rank} Z-shard {} exceeded local bound {max_allowed_shard}",
                g.local_len()
            );
            assert!(
                g.allocated_shard_capacity() <= max_allowed_any,
                "rank {rank} capacity {} exceeded pencil bound {max_allowed_any}",
                g.allocated_shard_capacity()
            );
            assert!(
                g.allocated_shard_capacity() < nx * ny * nz || num_ranks == 1,
                "rank {rank} must never allocate full 3D grid"
            );

            g
        })
        .collect();

    // Forward 3D Pencil FFT (Z -> Y -> X).
    let fwd_stats = execute_local_pencil_fft(&mut shards, Direction::Forward, false).unwrap();

    let mut total_sent = 0_u64;
    let mut total_recv = 0_u64;
    let mut total_overlapped = 0_usize;

    for (rank, st) in fwd_stats.iter().enumerate() {
        assert_eq!(shards[rank].orientation(), PencilAxis::X);
        total_sent += st.wire_bytes_sent;
        total_recv += st.wire_bytes_received;
        total_overlapped += st.overlapped_receives;
    }

    assert_eq!(total_sent, total_recv);
    assert_eq!(total_sent as usize, topo.theoretical_p2p_wire_bytes(16));

    // Verify strictly > 2x less wire traffic than hub-and-spoke coordinator FFT!
    let hub_bytes = topo.hub_and_spoke_wire_bytes(16) as u64;
    assert!(
        total_sent * 2 < hub_bytes,
        "P2P wire traffic ({total_sent} B) must be >2x smaller than hub-and-spoke ({hub_bytes} B)"
    );

    if nx * ny * nz >= 32 * 48 * 64 && micro_batches >= 4 && num_ranks >= 4 {
        assert!(
            total_overlapped > 0,
            "expected pipelined comm-compute overlap (overlapped_receives > 0) on {nx}x{ny}x{nz} ({px}x{py})"
        );
    }

    // Verify every single global voxel across all ranks matches `FftPlan3D` to < 1e-13!
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    let mut covered = 0_usize;

    for shard in &shards {
        let b = shard.local_box();
        let data = shard.local_slice();

        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    let got = data[b.linear_index(lx, ly, lz)];
                    let want = ref_grid[(gx * ny + gy) * nz + gz];
                    err2 += (got - want).norm_sqr();
                    ref2 += want.norm_sqr();
                    covered += 1;
                }
            }
        }
    }

    assert_eq!(covered, nx * ny * nz);
    let rel_fwd = (err2 / ref2.max(1e-30)).sqrt();
    assert!(
        rel_fwd < 1e-13,
        "3D Pencil FFT {nx}x{ny}x{nz} ({px}x{py}) forward rel L2 error {rel_fwd:.3e} >= 1e-13"
    );

    // Inverse normalized 3D Pencil FFT (X -> Y -> Z) must round-trip back to original spatial grid!
    let inv_stats = execute_local_pencil_fft(&mut shards, Direction::Inverse, true).unwrap();
    let inv_sent: u64 = inv_stats.iter().map(|s| s.wire_bytes_sent).sum();
    assert!(inv_sent * 2 < hub_bytes);

    let mut rt_err2 = 0.0_f64;
    let mut rt_ref2 = 0.0_f64;

    for shard in &shards {
        assert_eq!(shard.orientation(), PencilAxis::Z);
        let b = shard.local_box();
        let data = shard.local_slice();

        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    let got = data[b.linear_index(lx, ly, lz)];
                    let want = ref_orig[(gx * ny + gy) * nz + gz];
                    rt_err2 += (got - want).norm_sqr();
                    rt_ref2 += want.norm_sqr();
                }
            }
        }
    }

    let rel_rt = (rt_err2 / rt_ref2.max(1e-30)).sqrt();
    assert!(
        rel_rt < 1e-13,
        "3D Pencil FFT {nx}x{ny}x{nz} ({px}x{py}) round-trip rel L2 error {rel_rt:.3e} >= 1e-13"
    );
}

#[test]
fn pencil_3d_non_cubic_and_cubic_parity_sub_1e13() {
    // Non-cubic 32x48x64 and cubic 64x64x64 across 2x2 and 2x4 pencil grids!
    verify_3d_grid_f64(32, 48, 64, 2, 2, 4);
    verify_3d_grid_f64(32, 48, 64, 2, 4, 4);
    verify_3d_grid_f64(64, 64, 64, 2, 2, 4);
    verify_3d_grid_f64(64, 64, 64, 2, 4, 4);

    // Prime / non-divisible dimensions across 2x3 and 3x2 grids.
    verify_3d_grid_f64(13, 17, 19, 2, 3, 3);
    verify_3d_grid_f64(13, 17, 19, 3, 2, 3);

    // Single-precision `f32` parity check on 32x48x32 (2x2).
    let (nx, ny, nz) = (32, 48, 32);
    let topo = PencilTopology::new_3d(nx, ny, nz, 2, 2).unwrap();
    let cfg = PencilConfig::new(4);

    let mut ref32: Vec<Complex32> = Vec::with_capacity(nx * ny * nz);
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let v = synthetic_3d(x, y, z, ny, nz);
                ref32.push(Complex32::new(v.re as f32, v.im as f32));
            }
        }
    }
    let plan32 = FftPlan3D::<f32>::new(nx, ny, nz).unwrap();
    plan32.forward_in_place(&mut ref32).unwrap();

    let mut shards32: Vec<DistributedPencilGrid<f32>> = (0..4)
        .map(|r| {
            DistributedPencilGrid::<f32>::from_fn(topo, r, cfg, |gx, gy, gz| {
                let v = synthetic_3d(gx, gy, gz, ny, nz);
                Complex32::new(v.re as f32, v.im as f32)
            })
            .unwrap()
        })
        .collect();

    let _ = execute_local_pencil_fft(&mut shards32, Direction::Forward, false).unwrap();

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for shard in &shards32 {
        let b = shard.local_box();
        let data = shard.local_slice();
        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    let g = data[b.linear_index(lx, ly, lz)];
                    let w = ref32[(gx * ny + gy) * nz + gz];
                    let dr = f64::from(g.re - w.re);
                    let di = f64::from(g.im - w.im);
                    err2 += dr * dr + di * di;
                    ref2 += f64::from(w.re).powi(2) + f64::from(w.im).powi(2);
                }
            }
        }
    }
    assert!((err2 / ref2.max(1e-30)).sqrt() < 1e-5);
}

#[test]
fn pencil_2d_distributed_fft_parity() {
    let (nx, ny) = (64usize, 96usize);
    let topo = PencilTopology::new_2d(nx, ny, 4).unwrap();
    let cfg = PencilConfig::new(4);

    let mut ref2d = Vec::with_capacity(nx * ny);
    for x in 0..nx {
        for y in 0..ny {
            ref2d.push(synthetic_3d(x, y, 0, ny, 1));
        }
    }
    let orig2d = ref2d.clone();
    let plan2d = FftPlan2D::<f64>::new(nx, ny).unwrap();
    plan2d.forward_in_place(&mut ref2d).unwrap();

    let mut shards: Vec<DistributedPencilGrid<f64>> = (0..4)
        .map(|r| {
            DistributedPencilGrid::<f64>::from_fn(topo, r, cfg, |gx, gy, _| {
                synthetic_3d(gx, gy, 0, ny, 1)
            })
            .unwrap()
        })
        .collect();

    let fwd_stats = execute_local_pencil_fft(&mut shards, Direction::Forward, false).unwrap();
    for st in &fwd_stats {
        assert_eq!(st.axis_sweeps, 2);
        assert_eq!(st.transpose_phases, 1);
    }

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for shard in &shards {
        assert_eq!(shard.orientation(), PencilAxis::X);
        let b = shard.local_box();
        let data = shard.local_slice();
        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                let (gx, gy, _) = b.global_coords(lx, ly, 0);
                let got = data[b.linear_index(lx, ly, 0)];
                let want = ref2d[gx * ny + gy];
                err2 += (got - want).norm_sqr();
                ref2 += want.norm_sqr();
            }
        }
    }
    assert!((err2 / ref2).sqrt() < 1e-13);

    let _ = execute_local_pencil_fft(&mut shards, Direction::Inverse, true).unwrap();
    let mut rt2 = 0.0_f64;
    let mut orig2 = 0.0_f64;
    for shard in &shards {
        assert_eq!(shard.orientation(), PencilAxis::Z);
        let b = shard.local_box();
        let data = shard.local_slice();
        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                let (gx, gy, _) = b.global_coords(lx, ly, 0);
                let got = data[b.linear_index(lx, ly, 0)];
                let want = orig2d[gx * ny + gy];
                rt2 += (got - want).norm_sqr();
                orig2 += want.norm_sqr();
            }
        }
    }
    assert!((rt2 / orig2).sqrt() < 1e-13);
}

#[test]
fn pencil_3d_transpose_to_bit_identical_roundtrip() {
    use furrier::distributed::LocalPeerMesh;

    let (nx, ny, nz) = (18usize, 22usize, 26usize);
    let topo = PencilTopology::new_3d(nx, ny, nz, 2, 4).unwrap();
    let cfg = PencilConfig::new(3);
    let num_ranks = topo.num_ranks();

    let mut shards: Vec<DistributedPencilGrid<f64>> = (0..num_ranks)
        .map(|r| {
            DistributedPencilGrid::<f64>::from_fn(topo, r, cfg, |gx, gy, gz| {
                Complex64::new((gx * 1000 + gy) as f64, gz as f64)
            })
            .unwrap()
        })
        .collect();

    let max_pkt = topo.max_packet_bytes(16, cfg.micro_batches);
    let mut txs = LocalPeerMesh::new(topo, max_pkt, cfg.micro_batches)
        .unwrap()
        .into_endpoints();

    thread::scope(|s| {
        for (shard, mut tx) in shards.iter_mut().zip(txs.drain(..)) {
            s.spawn(move || {
                shard.transpose_to(PencilAxis::Y, &mut tx).unwrap();
                assert_eq!(shard.orientation(), PencilAxis::Y);
                shard.transpose_to(PencilAxis::X, &mut tx).unwrap();
                assert_eq!(shard.orientation(), PencilAxis::X);
                shard.transpose_to(PencilAxis::Z, &mut tx).unwrap();
                assert_eq!(shard.orientation(), PencilAxis::Z);
            });
        }
    });

    for shard in &shards {
        let b = shard.local_box();
        let data = shard.local_slice();
        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    assert_eq!(
                        data[b.linear_index(lx, ly, lz)],
                        Complex64::new((gx * 1000 + gy) as f64, gz as f64)
                    );
                }
            }
        }
    }
}

#[cfg(feature = "cluster")]
#[test]
fn pencil_3d_cluster_peer_transport_live_tcp_parity() {
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};

    use furrier::distributed::{ClusterPeerEndpoint, ClusterPeerTransport};

    let (nx, ny, nz) = (16usize, 24usize, 32usize);
    let topo = PencilTopology::new_3d(nx, ny, nz, 2, 2).unwrap();
    let cfg = PencilConfig::new(4);
    let num_ranks = topo.num_ranks();

    // Ground-truth single-node 3D FFT.
    let mut ref_grid = Vec::with_capacity(nx * ny * nz);
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                ref_grid.push(synthetic_3d(x, y, z, ny, nz));
            }
        }
    }
    let ref_orig = ref_grid.clone();
    let ref_plan = FftPlan3D::<f64>::new(nx, ny, nz).unwrap();
    ref_plan.forward_in_place(&mut ref_grid).unwrap();

    // Bind 4 direct peer-to-peer `cauldrun-cluster` endpoints (ZERO central coordinator!).
    let endpoints: Vec<ClusterPeerEndpoint> = (0..num_ranks)
        .map(|r| {
            let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
            ClusterPeerEndpoint::bind(r, addr, format!("p2p-rank-{r}")).unwrap()
        })
        .collect();
    let addrs: Vec<SocketAddr> = endpoints
        .iter()
        .map(ClusterPeerEndpoint::local_addr)
        .collect();

    let mut transports: Vec<ClusterPeerTransport> = endpoints
        .into_iter()
        .map(|ep| ep.connect_peers(&addrs).unwrap())
        .collect();

    let mut shards: Vec<DistributedPencilGrid<f64>> = (0..num_ranks)
        .map(|r| {
            DistributedPencilGrid::<f64>::from_fn(topo, r, cfg, |gx, gy, gz| {
                synthetic_3d(gx, gy, gz, ny, nz)
            })
            .unwrap()
        })
        .collect();

    // Forward over live loopback TCP P2P links.
    let fwd_stats = thread::scope(|s| {
        let mut hs = Vec::with_capacity(num_ranks);
        for (shard, tx) in shards.iter_mut().zip(transports.iter_mut()) {
            hs.push(s.spawn(move || shard.forward(tx).unwrap()));
        }
        hs.into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });

    let total_sent: u64 = fwd_stats.iter().map(|st| st.wire_bytes_sent).sum();
    let hub_bytes = topo.hub_and_spoke_wire_bytes(16) as u64;
    assert_eq!(total_sent as usize, topo.theoretical_p2p_wire_bytes(16));
    assert!(total_sent * 2 < hub_bytes);

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for shard in &shards {
        assert_eq!(shard.orientation(), PencilAxis::X);
        let b = shard.local_box();
        let data = shard.local_slice();
        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    let got = data[b.linear_index(lx, ly, lz)];
                    let want = ref_grid[(gx * ny + gy) * nz + gz];
                    err2 += (got - want).norm_sqr();
                    ref2 += want.norm_sqr();
                }
            }
        }
    }
    assert!((err2 / ref2).sqrt() < 1e-13);

    // Inverse normalized round-trip over live loopback TCP P2P links.
    thread::scope(|s| {
        for (shard, tx) in shards.iter_mut().zip(transports.iter_mut()) {
            s.spawn(move || {
                let _ = shard.inverse_normalized(tx).unwrap();
            });
        }
    });

    let mut rt2 = 0.0_f64;
    let mut orig2 = 0.0_f64;
    for shard in &shards {
        assert_eq!(shard.orientation(), PencilAxis::Z);
        let b = shard.local_box();
        let data = shard.local_slice();
        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    let got = data[b.linear_index(lx, ly, lz)];
                    let want = ref_orig[(gx * ny + gy) * nz + gz];
                    rt2 += (got - want).norm_sqr();
                    orig2 += want.norm_sqr();
                }
            }
        }
    }
    assert!((rt2 / orig2).sqrt() < 1e-13);

    for tx in transports {
        tx.shutdown();
    }
}
