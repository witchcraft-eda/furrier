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
