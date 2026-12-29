//! CPU vs GPU (Metal / AMD HIP) FFT throughput benchmark.

use std::hint::black_box;
use std::time::Instant;

use furrier::prelude::*;

struct RepeatingSliceSource<'a> {
    tile: &'a [f64],
    rem: usize,
}

impl SampleChunkSource<f64> for RepeatingSliceSource<'_> {
    fn next_chunk(&mut self, buf: &mut [f64]) -> Result<usize, furrier::spectral::SpectralError> {
        if self.rem == 0 {
            return Ok(0);
        }

        let take = self.rem.min(buf.len()).min(self.tile.len());
        buf[..take].copy_from_slice(&self.tile[..take]);
        self.rem -= take;
        Ok(take)
    }
}

struct RepeatingBytes<'a> {
    tile: &'a [u8],
    rem: usize,
}

impl std::io::Read for RepeatingBytes<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.rem == 0 {
            return Ok(0);
        }

        let take = self.rem.min(out.len()).min(self.tile.len());
        out[..take].copy_from_slice(&self.tile[..take]);
        self.rem -= take;
        Ok(take)
    }
}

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

        // MetalFftGraph multi-pass overhead (16-pass prepared replay vs fresh prepare+execute)
        let mut graph = MetalFftGraph::new().unwrap();
        for i in 0..8 {
            let dir = if i % 2 == 0 {
                Direction::Forward
            } else {
                Direction::Inverse
            };
            let norm = if i % 2 == 0 {
                Normalization::Unnormalized
            } else {
                Normalization::Normalized
            };
            gpu.encode_shared(&shared, GraphScratch::Auto, batch, dir, norm, &mut graph)
                .unwrap();
        }
        let mut ws = MetalWorkspace::new().unwrap();
        let prep = graph.prepare_with_workspace(&mut ws).unwrap();
        // SAFETY: exclusive GPU access to `shared`.
        unsafe { prep.execute().unwrap() };
        let g_iters = 20usize;
        let t_prep = Instant::now();
        let mut gpu_sum_us = 0.0;
        for _ in 0..g_iters {
            // SAFETY: exclusive GPU access to `shared`.
            let rec = unsafe { prep.execute_timed().unwrap() };
            gpu_sum_us += (rec.gpu_end_s - rec.gpu_start_s) * 1e6;
        }
        let wall_us = t_prep.elapsed().as_secs_f64() * 1e6 / (g_iters as f64);
        let avg_gpu_us = gpu_sum_us / (g_iters as f64);

        let mut submit_sum_us = 0.0;
        for _ in 0..g_iters {
            let t_sub = Instant::now();
            // SAFETY: exclusive GPU access to `shared`.
            let flight = unsafe { prep.submit_async().unwrap() };
            submit_sum_us += t_sub.elapsed().as_secs_f64() * 1e6;
            flight.wait().unwrap();
        }
        let cpu_submit_us = submit_sum_us / (g_iters as f64);

        println!(
            "MetalFftGraph 8-pass ({batch}x{n}) prepared: wall={wall_us:7.2} us | gpu={avg_gpu_us:7.2} us | cpu_submit={cpu_submit_us:6.2} us"
        );

        // Mixed-radix 7-smooth SRAM FFT (`N=960` & `N=1000`, FP32)
        for &mn in &[480usize, 960, 1000] {
            let mplan = MetalFftPlan::<f32>::new(mn).unwrap();
            let mut mbuf = ctx.alloc_shared::<[f32; 2]>(batch * mn).unwrap();
            let msb = mplan.scratch_bytes(batch);
            let mut mscr = (msb > 0).then(|| ctx.alloc_shared_bytes(msb).unwrap());
            mplan
                .process_shared(
                    &mut mbuf,
                    mscr.as_mut(),
                    batch,
                    Direction::Forward,
                    Normalization::Unnormalized,
                )
                .unwrap();
            let t_m = Instant::now();
            for _ in 0..iters {
                mplan
                    .process_shared(
                        &mut mbuf,
                        mscr.as_mut(),
                        batch,
                        Direction::Forward,
                        Normalization::Unnormalized,
                    )
                    .unwrap();
            }
            let us_m = t_m.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            println!("Metal FP32 mixed SRAM batch={batch}x{mn}: {us_m:7.2} us");
        }

        // ---- FR30: GPU-Resident Batched NUFFT, MetalCztPlan, MetalChannelizer, Fused DSP Graph ----
        {
            // 1. Batched multi-channel GPU-resident 1D NUFFT (16 channels x 4096 pts -> 1024 modes)
            let b_ch = 16usize;
            let n_pts = 4096usize;
            let n_modes = 1024usize;
            let x_pts: Vec<f32> = (0..n_pts)
                .map(|j| {
                    -std::f32::consts::PI
                        + (2.0 * std::f32::consts::PI) * ((j as f32) * 0.618_034).fract()
                })
                .collect();
            let c_pts: Vec<Complex32> = (0..b_ch * n_pts)
                .map(|i| Complex32::new(((i as f32) * 0.13).cos(), ((i as f32) * 0.19).sin()))
                .collect();

            let cpu_nufft = NufftPlan1D::<f32>::new(n_modes, NufftOptions::new(1e-6)).unwrap();
            let mut cpu_modes = vec![Complex32::ZERO; n_modes];
            let mut cpu_ws = FftWorkspace::new();
            let t_cn = Instant::now();
            for ch in 0..b_ch {
                cpu_nufft
                    .type1_with(
                        &x_pts,
                        &c_pts[ch * n_pts..(ch + 1) * n_pts],
                        &mut cpu_modes,
                        Direction::Forward,
                        &mut cpu_ws,
                    )
                    .unwrap();
            }
            let us_cpu_nufft = t_cn.elapsed().as_secs_f64() * 1e6;

            let gpu_nufft = MetalNufftPlan1D::<f32>::new(n_modes, NufftOptions::new(1e-6)).unwrap();
            let mut x_buf = ctx.alloc_shared::<f32>(n_pts).unwrap();
            x_buf.as_mut_slice::<f32>(n_pts).copy_from_slice(&x_pts);
            let c_buf = ctx.alloc_shared::<[f32; 2]>(b_ch * n_pts).unwrap();
            let mut m_buf = ctx.alloc_shared::<[f32; 2]>(b_ch * n_modes).unwrap();
            let mut mws = MetalWorkspace::with_context(ctx);
            gpu_nufft
                .execute_type1_batched_shared(
                    &x_buf,
                    &c_buf,
                    &mut m_buf,
                    n_pts,
                    b_ch,
                    Direction::Forward,
                    &mut mws,
                )
                .unwrap();

            let n_it = 20usize;
            let t_gn = Instant::now();
            for _ in 0..n_it {
                gpu_nufft
                    .execute_type1_batched_shared(
                        &x_buf,
                        &c_buf,
                        &mut m_buf,
                        n_pts,
                        b_ch,
                        Direction::Forward,
                        &mut mws,
                    )
                    .unwrap();
            }
            let us_gpu_nufft = t_gn.elapsed().as_secs_f64() * 1e6 / (n_it as f64);
            println!(
                "FR30 NUFFT1D Type-1 ({b_ch}ch x {n_pts}pts -> {n_modes}m): CPU={us_cpu_nufft:8.1} us | Metal GPU-resident={us_gpu_nufft:7.1} us ({:.2}x)",
                us_cpu_nufft / us_gpu_nufft
            );

            // 2. MetalCztPlan vs CPU CztPlan (64 channels x 1024 -> 256 Zoom-FFT)
            let z_batch = 64usize;
            let z_in = 1024usize;
            let z_out = 256usize;
            let cpu_czt = CztPlan::<f32>::zoom_fft(z_in, z_out, -0.1, 0.1, true).unwrap();
            let z_sig = vec![Complex32::new(0.5, -0.25); z_batch * z_in];
            let mut z_res = vec![Complex32::ZERO; z_out];
            let t_cz = Instant::now();
            for b in 0..z_batch {
                cpu_czt
                    .process_with(&z_sig[b * z_in..(b + 1) * z_in], &mut z_res, &mut cpu_ws)
                    .unwrap();
            }
            let us_cpu_czt = t_cz.elapsed().as_secs_f64() * 1e6;

            let gpu_czt = MetalCztPlan::<f32>::zoom_fft(z_in, z_out, -0.1, 0.1, true).unwrap();
            let z_in_buf = ctx.alloc_shared::<[f32; 2]>(z_batch * z_in).unwrap();
            let z_out_buf = ctx.alloc_shared::<[f32; 2]>(z_batch * z_out).unwrap();
            let z_scr_buf = ctx
                .alloc_shared_bytes(gpu_czt.scratch_bytes(z_batch))
                .unwrap();
            let prep_czt = gpu_czt
                .prepare_shared(&z_in_buf, &z_out_buf, &z_scr_buf, z_batch)
                .unwrap();
            // SAFETY: exclusive GPU access to buffers.
            unsafe { prep_czt.execute().unwrap() };
            let t_gz = Instant::now();
            for _ in 0..n_it {
                // SAFETY: exclusive GPU access to buffers.
                unsafe { prep_czt.execute().unwrap() };
            }
            let us_gpu_czt = t_gz.elapsed().as_secs_f64() * 1e6 / (n_it as f64);
            println!(
                "FR30 Zoom-FFT CZT ({z_batch}x {z_in}->{z_out} f32): CPU={us_cpu_czt:8.1} us | MetalCztPlan ICB={us_gpu_czt:7.1} us ({:.2}x)",
                us_cpu_czt / us_gpu_czt
            );

            // 3. MetalChannelizer vs CPU PolyphaseChannelizer (M=16, P=16, 4096 frames = 65536 samples)
            let m_ch = 16usize;
            let p_taps = 16usize;
            let n_frames = 4096usize;
            let total_ch = m_ch * n_frames;
            let wb_sig = vec![Complex32::new(0.4, -0.3); total_ch];
            let mut cpu_ch = PolyphaseChannelizer::<f32>::new(
                ChannelizerConfig::new(m_ch).with_taps_per_channel(p_taps),
            )
            .unwrap();
            let mut ch_frame_out = vec![Complex32::ZERO; m_ch];
            let t_cch = Instant::now();
            for f in 0..n_frames {
                cpu_ch
                    .process_frame_with(
                        &wb_sig[f * m_ch..(f + 1) * m_ch],
                        &mut ch_frame_out,
                        &mut cpu_ws,
                    )
                    .unwrap();
            }
            let us_cpu_ch = t_cch.elapsed().as_secs_f64() * 1e6;

            let gpu_ch = MetalChannelizer::<f32>::new(m_ch, p_taps, 105.0, 0.85).unwrap();
            let wb_buf = ctx.alloc_shared::<[f32; 2]>(total_ch).unwrap();
            let ch_out_buf = ctx.alloc_shared::<[f32; 2]>(total_ch).unwrap();
            let prep_ch = gpu_ch
                .prepare_analyze_shared(&wb_buf, &ch_out_buf, None, n_frames)
                .unwrap();
            // SAFETY: exclusive GPU access to buffers.
            unsafe { prep_ch.execute().unwrap() };
            let t_gch = Instant::now();
            for _ in 0..n_it {
                // SAFETY: exclusive GPU access to buffers.
                unsafe { prep_ch.execute().unwrap() };
            }
            let us_gpu_ch = t_gch.elapsed().as_secs_f64() * 1e6 / (n_it as f64);
            println!(
                "FR30 Channelizer DDC (M={m_ch}, P={p_taps}, {n_frames}f f32): CPU={us_cpu_ch:8.1} us | MetalChannelizer ICB={us_gpu_ch:7.1} us ({:.2}x)",
                us_cpu_ch / us_gpu_ch
            );

            // 4. Fused Single-Graph DSP Chain (`channelize -> zoom + NUFFT -> Welch + STFT`)
            //    vs separate sequential command-buffer submissions
            let fm = 8usize;
            let ff = 512usize;
            let ftot = fm * ff;
            let f_chan = MetalChannelizer::<f32>::new(fm, 12, 95.0, 0.85).unwrap();
            let f_czt = MetalCztPlan::<f32>::zoom_fft(ff, 128, -0.15, 0.15, true).unwrap();
            let f_nufft = MetalNufftPlan1D::<f32>::new(128, NufftOptions::new(1e-6)).unwrap();
            let hann: Vec<f32> = (0..64)
                .map(|i| {
                    (0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64) / 64.0).cos()) as f32
                })
                .collect();
            let f_welch = MetalWelchPlan::<f32>::new(&hann, 32, 64, true, true).unwrap();
            let f_stft = MetalStftPlan::<f32>::new(&hann, 32, 64, false).unwrap();

            let b_wb = ctx.alloc_shared::<[f32; 2]>(ftot).unwrap();
            let mut b_sub = ctx.alloc_shared::<[f32; 2]>(ftot).unwrap();
            let mut b_real = ctx.alloc_shared::<f32>(ftot).unwrap();
            let mut b_x = ctx.alloc_shared::<f32>(ff).unwrap();
            for (j, slot) in b_x.as_mut_slice::<f32>(ff).iter_mut().enumerate() {
                *slot = -std::f32::consts::PI
                    + (2.0 * std::f32::consts::PI) * ((j as f32) / (ff as f32));
            }
            let mut b_czt = ctx.alloc_shared::<[f32; 2]>(fm * 128).unwrap();
            let mut b_nuf = ctx.alloc_shared::<[f32; 2]>(fm * 128).unwrap();
            let mut b_wel = ctx.alloc_shared::<f32>(fm * f_welch.bins()).unwrap();
            let mut b_stf = ctx
                .alloc_shared::<[f32; 2]>(fm * f_stft.frame_count(ff) * f_stft.freq_bins())
                .unwrap();

            // Separate passes (5 independent command buffers with host sync between each!)
            let mut ws_sep = MetalWorkspace::with_context(ctx);
            let run_separate = |ws: &mut MetalWorkspace,
                                b_sub: &mut SharedMetalBuffer,
                                b_real: &mut SharedMetalBuffer,
                                b_czt: &mut SharedMetalBuffer,
                                b_nuf: &mut SharedMetalBuffer,
                                b_wel: &mut SharedMetalBuffer,
                                b_stf: &mut SharedMetalBuffer| {
                f_chan
                    .analyze_shared_with(&b_wb, b_sub, ff, true, ws)
                    .unwrap();
                f_czt.process_shared_with(b_sub, b_czt, fm, ws).unwrap();
                f_nufft
                    .execute_type1_batched_shared(
                        &b_x,
                        b_sub,
                        b_nuf,
                        ff,
                        fm,
                        Direction::Forward,
                        ws,
                    )
                    .unwrap();
                let mut g_c2r = MetalFftGraph::with_context(ctx);
                g_c2r
                    .encode_complex_to_real::<f32>(&*b_sub, &*b_real, ftot)
                    .unwrap();
                // SAFETY: exclusive access.
                unsafe { g_c2r.execute().unwrap() };
                let mut g_w = MetalFftGraph::with_context(ctx);
                g_w.encode_welch(
                    &f_welch,
                    &*b_real,
                    &*b_wel,
                    GraphScratch::Auto,
                    ff,
                    fm,
                    1000.0,
                    true,
                )
                .unwrap();
                // SAFETY: exclusive access.
                unsafe { g_w.execute_with_workspace(ws).unwrap() };
                let mut g_s = MetalFftGraph::with_context(ctx);
                g_s.encode_stft(&f_stft, &*b_real, &*b_stf, GraphScratch::Auto, ff, fm)
                    .unwrap();
                // SAFETY: exclusive access.
                unsafe { g_s.execute_with_workspace(ws).unwrap() };
            };
            run_separate(
                &mut ws_sep,
                &mut b_sub,
                &mut b_real,
                &mut b_czt,
                &mut b_nuf,
                &mut b_wel,
                &mut b_stf,
            );
            let t_sep = Instant::now();
            for _ in 0..n_it {
                run_separate(
                    &mut ws_sep,
                    &mut b_sub,
                    &mut b_real,
                    &mut b_czt,
                    &mut b_nuf,
                    &mut b_wel,
                    &mut b_stf,
                );
            }
            let us_sep = t_sep.elapsed().as_secs_f64() * 1e6 / (n_it as f64);

            // Fused single-graph PreparedMetalGraph (ONE command buffer, 0 mid-pipeline host syncs!)
            let mut g_fused = MetalFftGraph::with_context(ctx);
            let t_sub = g_fused.alloc_transient(ftot * 8).unwrap();
            let t_real = g_fused.alloc_transient(ftot * 4).unwrap();
            g_fused
                .encode_channelize(&f_chan, &b_wb, t_sub, GraphScratch::Auto, ff, true)
                .unwrap();
            g_fused
                .encode_czt(&f_czt, t_sub, &b_czt, GraphScratch::Auto, fm)
                .unwrap();
            g_fused
                .encode_nufft_type1(&f_nufft, &b_x, t_sub, &b_nuf, ff, fm, Direction::Forward)
                .unwrap();
            g_fused
                .encode_complex_to_real::<f32>(t_sub, t_real, ftot)
                .unwrap();
            g_fused
                .encode_welch(
                    &f_welch,
                    t_real,
                    &b_wel,
                    GraphScratch::Auto,
                    ff,
                    fm,
                    1000.0,
                    true,
                )
                .unwrap();
            g_fused
                .encode_stft(&f_stft, t_real, &b_stf, GraphScratch::Auto, ff, fm)
                .unwrap();
            let mem_p = g_fused.transient_memory_plan();
            let mut ws_f = MetalWorkspace::with_context(ctx);
            let prep_f = g_fused.prepare_with_workspace(&mut ws_f).unwrap();
            // SAFETY: exclusive GPU access to buffers.
            unsafe { prep_f.execute().unwrap() };
            let t_fus = Instant::now();
            for _ in 0..n_it {
                // SAFETY: exclusive GPU access to buffers.
                unsafe { prep_f.execute().unwrap() };
            }
            let us_fus = t_fus.elapsed().as_secs_f64() * 1e6 / (n_it as f64);
            println!(
                "FR30 Fused DSP Graph (chan->zoom+NUFFT->Welch+STFT): separate={us_sep:7.1} us | fused ICB={us_fus:7.1} us ({:.2}x) | transient peak={}B vs unaliased={}B",
                us_sep / us_fus,
                mem_p.peak_bytes(),
                mem_p.unaliased_bytes(),
            );
        }
    }

    // ---- FR27: DistributedPencilGrid (Overlapped P2P) vs Hub-and-Spoke & Single-Node 3D FFT ----
    {
        for &(nx, ny, nz, px, py) in &[
            (32usize, 48usize, 64usize, 2usize, 2usize),
            (64, 64, 64, 2, 2),
            (64, 64, 64, 2, 4),
        ] {
            let topo = PencilTopology::new_3d(nx, ny, nz, px, py).unwrap();
            let cfg = PencilConfig::new(4);
            let mut shards: Vec<DistributedPencilGrid<f64>> = (0..topo.num_ranks())
                .map(|r| {
                    DistributedPencilGrid::<f64>::from_fn(topo, r, cfg, |gx, gy, gz| {
                        let i = ((gx * ny + gy) * nz + gz) as f64;
                        Complex64::new((i * 0.03).sin(), (i * 0.05).cos())
                    })
                    .unwrap()
                })
                .collect();

            // Warmup + timed overlapped P2P pencil FFT (Z -> Y -> X + X -> Y -> Z round-trip).
            let _ = execute_local_pencil_fft(&mut shards, Direction::Forward, false).unwrap();
            let _ = execute_local_pencil_fft(&mut shards, Direction::Inverse, true).unwrap();

            let p_iters = 5usize;
            let mut wire_bytes = 0u64;
            let mut overlapped = 0usize;
            let t_p = Instant::now();
            for _ in 0..p_iters {
                let st = execute_local_pencil_fft(&mut shards, Direction::Forward, false).unwrap();
                wire_bytes = st.iter().map(|s| s.wire_bytes_sent).sum();
                overlapped += st.iter().map(|s| s.overlapped_receives).sum::<usize>();
                let _ = execute_local_pencil_fft(&mut shards, Direction::Inverse, true).unwrap();
            }
            let ms_p2p = t_p.elapsed().as_secs_f64() * 1e3 / ((2 * p_iters) as f64);

            // Single-node FftPlan3D reference latency
            let p3 = FftPlan3D::<f64>::new(nx, ny, nz).unwrap();
            let mut full = vec![Complex64::new(0.25, -0.5); nx * ny * nz];
            let mut ws3 = FftWorkspace::new();
            p3.forward_with(&mut full, &mut ws3).unwrap();
            let t_s = Instant::now();
            for _ in 0..p_iters {
                p3.forward_with(black_box(&mut full), &mut ws3).unwrap();
            }
            let ms_1t = t_s.elapsed().as_secs_f64() * 1e3 / (p_iters as f64);

            let hub_bytes = topo.hub_and_spoke_wire_bytes(16) as f64;
            println!(
                "FR27 Pencil3D {nx}x{ny}x{nz} ({px}x{py}): 1T-CPU={ms_1t:6.2} ms | P2P-Pencil={ms_p2p:6.2} ms ({:.2}x) | wire={:.2} MB vs hub={:.2} MB ({:.1}x less) | overlapped_pkts={}",
                ms_1t / ms_p2p,
                (wire_bytes as f64) / 1e6,
                hub_bytes / 1e6,
                hub_bytes / (wire_bytes.max(1) as f64),
                overlapped / p_iters,
            );
        }
    }

    // OutOfCoreSpectralReader streaming throughput (16M f64 samples = 128 MB)
    {
        let total_samps = 16_000_000usize;
        let data: Vec<f64> = (0..65_536)
            .map(|i| (i as f64 * 0.013).sin() + 0.25 * (i as f64 * 0.071).cos())
            .collect();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut reader = OutOfCoreSpectralReader::<f64>::new(65_536).unwrap();
        let opts = WelchOptions::new(1024).with_overlap(512);
        let mut src = RepeatingSliceSource {
            tile: &data,
            rem: total_samps,
        };
        let t_w = Instant::now();
        let psd = reader.welch(&mut src, 1e6, opts).unwrap();
        let sec_w = t_w.elapsed().as_secs_f64();
        let ms_s = (total_samps as f64) / sec_w / 1e6;
        let mb_s = (total_samps as f64 * 8.0) / sec_w / 1e6;
        black_box(psd.values[1]);
        println!(
            "OutOfCoreSpectralReader Welch (16M f64, seg=1024): {:.3} s | {ms_s:6.1} Ms/s | {mb_s:7.1} MB/s",
            sec_w
        );

        let mut le_src = LeF64ReaderSource::new(
            RepeatingBytes {
                tile: &bytes,
                rem: total_samps * 8,
            },
            65_536,
        );
        let t_le = Instant::now();
        let psd_le = reader.welch(&mut le_src, 1e6, opts).unwrap();
        let sec_le = t_le.elapsed().as_secs_f64();
        let ms_s_le = (total_samps as f64) / sec_le / 1e6;
        let mb_s_le = (total_samps as f64 * 8.0) / sec_le / 1e6;
        black_box(psd_le.values[1]);
        println!(
            "OutOfCoreSpectralReader LeF64+Welch (16M f64, 128 MB): {:.3} s | {ms_s_le:6.1} Ms/s | {mb_s_le:7.1} MB/s",
            sec_le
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
