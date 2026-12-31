use super::*;

#[test]
fn hip_graph_bit_identical_replay_and_vram_resident_plans() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let flight = ctx.create_flight().unwrap();
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // Helper: pack/unpack Complex64 <-> raw ds_float2 bytes on device via host roundtrip.
    let c64_to_raw_u32 = |data: &[Complex64]| -> Vec<u32> {
        let mut out = Vec::with_capacity(data.len() * 4);
        for z in data {
            let [rh, rl] = cauldrun_hip::f64_to_ds(z.re);
            let [ih, il] = cauldrun_hip::f64_to_ds(z.im);
            out.extend_from_slice(&[rh.to_bits(), rl.to_bits(), ih.to_bits(), il.to_bits()]);
        }
        out
    };
    let f64_to_raw_u32 = |data: &[f64]| -> Vec<u32> {
        let mut out = Vec::with_capacity(data.len() * 2);
        for &v in data {
            let [hi, lo] = cauldrun_hip::f64_to_ds(v);
            out.extend_from_slice(&[hi.to_bits(), lo.to_bits()]);
        }
        out
    };

    // 1. Multi-pass 1D FFT (FourStepWave32 N=4096/8192/16384 and Stockham/composite N=3600)
    for &(batch, n) in &[(4usize, 4096usize), (4, 8192), (2, 16384), (4, 3600)] {
        let plan =
            HipFftPlan::<f64>::with_context_and_precision(ctx, n, HipFftPrecision::Auto).unwrap();
        let data = deterministic_complex64(batch * n, 3100 + n as u64);
        let raw_in = if plan.uses_double_single() {
            c64_to_raw_u32(&data)
        } else {
            data.iter()
                .flat_map(|z| {
                    let rb = z.re.to_bits();
                    let ib = z.im.to_bits();
                    [rb as u32, (rb >> 32) as u32, ib as u32, (ib >> 32) as u32]
                })
                .collect()
        };
        let bytes = raw_in.len() * 4;
        let sb = plan.scratch_bytes(batch);

        let mut dev_direct = ctx.alloc_device_bytes(bytes).unwrap();
        let mut scr_direct = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        dev_direct.copy_from_host(&raw_in).unwrap();
        // Direct ungraphed enqueue_device
        // SAFETY: buffers live through `flight.synchronize()`.
        unsafe {
            plan.enqueue_device(
                &mut dev_direct,
                scr_direct.as_mut(),
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &flight,
            )
            .unwrap();
        }
        flight.synchronize().unwrap();

        let mut dev_graph = ctx.alloc_device_bytes(bytes).unwrap();
        let scr_graph = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        dev_graph.copy_from_host(&raw_in).unwrap();
        let cap = plan
            .capture_device_graph(
                &dev_graph,
                scr_graph.as_ref(),
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert_eq!(cap.uses_graph(), ctx.supports_graphs());
        assert!(cap.node_count() >= 1);
        cap.upload(&flight).unwrap();
        // SAFETY: `plan`, `dev_graph`, `scr_graph` stay live through `launch_and_sync`.
        unsafe { cap.launch_and_sync(&flight).unwrap() };

        let mut out_direct = vec![0u32; raw_in.len()];
        let mut out_graph = vec![0u32; raw_in.len()];
        dev_direct.copy_to_host(&mut out_direct).unwrap();
        dev_graph.copy_to_host(&mut out_graph).unwrap();
        assert_eq!(
            out_direct, out_graph,
            "1D FFT len={n} HipGraph replay must be bit-identical to direct enqueue"
        );
    }

    // 2. RFFT 1D (fused N=4096 and multi-pass N=8192) forward & inverse graphs + device parity
    for &n in &[4096usize, 8192] {
        let batch = 4usize;
        let plan =
            HipRfftPlan::<f64>::with_context_and_precision(ctx, n, HipFftPrecision::Auto).unwrap();
        if n == 4096 {
            assert!(plan.uses_fused_lds());
        }
        let real_in = deterministic_real64(batch * n, 3200 + n as u64);
        let raw_in = if !ctx.prefers_native_fp64() {
            f64_to_raw_u32(&real_in)
        } else {
            real_in
                .iter()
                .flat_map(|v| {
                    let b = v.to_bits();
                    [b as u32, (b >> 32) as u32]
                })
                .collect()
        };
        let in_bytes = raw_in.len() * 4;
        let out_bytes = batch * plan.spectrum_len() * 16;
        let sb = plan.scratch_bytes(batch);

        let mut dev_in = ctx.alloc_device_bytes(in_bytes).unwrap();
        let mut dev_spec1 = ctx.alloc_device_bytes(out_bytes).unwrap();
        let dev_spec2 = ctx.alloc_device_bytes(out_bytes).unwrap();
        let mut dev_scr = (sb > 0).then(|| ctx.alloc_device_bytes(sb).unwrap());
        dev_in.copy_from_host(&raw_in).unwrap();

        plan.forward_device(&dev_in, &mut dev_spec1, dev_scr.as_mut(), batch, &flight)
            .unwrap();
        let cap_fwd = plan
            .capture_forward_graph(&dev_in, &dev_spec2, dev_scr.as_ref(), batch)
            .unwrap();
        assert_eq!(cap_fwd.uses_graph(), ctx.supports_graphs());
        // SAFETY: plan & buffers live through sync.
        unsafe { cap_fwd.launch_and_sync(&flight).unwrap() };

        let mut s1 = vec![0u32; out_bytes / 4];
        let mut s2 = vec![0u32; out_bytes / 4];
        dev_spec1.copy_to_host(&mut s1).unwrap();
        dev_spec2.copy_to_host(&mut s2).unwrap();
        assert_eq!(s1, s2, "RFFT len={n} graph must be bit-identical");

        let mut dev_rt1 = ctx.alloc_device_bytes(in_bytes).unwrap();
        let dev_rt2 = ctx.alloc_device_bytes(in_bytes).unwrap();
        plan.inverse_device(
            &dev_spec1,
            &mut dev_rt1,
            dev_scr.as_mut(),
            batch,
            Normalization::Normalized,
            &flight,
        )
        .unwrap();
        let cap_inv = plan
            .capture_inverse_graph(
                &dev_spec1,
                &dev_rt2,
                dev_scr.as_ref(),
                batch,
                Normalization::Normalized,
            )
            .unwrap();
        // SAFETY: plan & buffers live through sync.
        unsafe { cap_inv.launch_and_sync(&flight).unwrap() };
        let mut r1 = vec![0u32; in_bytes / 4];
        let mut r2 = vec![0u32; in_bytes / 4];
        dev_rt1.copy_to_host(&mut r1).unwrap();
        dev_rt2.copy_to_host(&mut r2).unwrap();
        assert_eq!(r1, r2, "IRFFT len={n} graph must be bit-identical");
    }

    // 3. 2D Complex FFT & RFFT + 3D Complex FFT VRAM-resident & HipGraph bit-identical
    let read_u32 = |buf: &cauldrun_hip::HipBuffer, count_u32: usize| -> Vec<u32> {
        let mut out = vec![0u32; count_u32];
        buf.copy_to_host(&mut out).unwrap();
        out
    };
    let c32_to_pairs =
        |v: &[Complex32]| -> Vec<[f32; 2]> { v.iter().map(|z| [z.re, z.im]).collect() };
    {
        let p2d = HipFftPlan2D::<f32>::new(64, 64).unwrap();
        let data: Vec<[f32; 2]> = deterministic_complex64(64 * 64, 3301)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d1 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut d2 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut scr = ctx.alloc_device_bytes(p2d.scratch_bytes(1)).unwrap();
        d1.copy_from_host(&data).unwrap();
        d2.copy_from_host(&data).unwrap();
        p2d.process_device(
            &mut d1,
            &mut scr,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &flight,
        )
        .unwrap();
        let cap = p2d
            .capture_device_graph(
                &d2,
                &scr,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert_eq!(cap.node_count(), 1, "64x64 FP32 uses single-pass 2D LDS");
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d1, data.len() * 2),
            read_u32(&d2, data.len() * 2),
            "2D FFT 64x64 HipGraph must be bit-identical"
        );

        // Verify zero-transpose 2-pass (128x128) and transposed 4-pass (48x48) graphs as well.
        for &(r, c, min_nodes) in &[(128usize, 128usize, 2usize), (48, 48, 4)] {
            let p2m = HipFftPlan2D::<f32>::new(r, c).unwrap();
            let data_m: Vec<[f32; 2]> = deterministic_complex64(r * c, (3310 + r) as u64)
                .into_iter()
                .map(|z| [z.re as f32, z.im as f32])
                .collect();
            let mut dm1 = ctx.alloc_device_bytes(data_m.len() * 8).unwrap();
            let mut dm2 = ctx.alloc_device_bytes(data_m.len() * 8).unwrap();
            let mut scrm = ctx
                .alloc_device_bytes(p2m.scratch_bytes(1).max(16))
                .unwrap();
            dm1.copy_from_host(&data_m).unwrap();
            dm2.copy_from_host(&data_m).unwrap();
            p2m.process_device(
                &mut dm1,
                &mut scrm,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
                &flight,
            )
            .unwrap();
            let capm = p2m
                .capture_device_graph(
                    &dm2,
                    &scrm,
                    1,
                    Direction::Forward,
                    Normalization::Unnormalized,
                )
                .unwrap();
            assert!(capm.node_count() >= min_nodes);
            // SAFETY: buffers live through sync.
            unsafe { capm.launch_and_sync(&flight).unwrap() };
            assert_eq!(
                read_u32(&dm1, data_m.len() * 2),
                read_u32(&dm2, data_m.len() * 2),
                "2D FFT {r}x{c} HipGraph must be bit-identical"
            );
        }

        let pr2d = HipRfftPlan2D::<f32>::new(32, 48).unwrap();
        let rdata: Vec<f32> = deterministic_real64(32 * 48, 3302)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut dr = ctx.alloc_device_bytes(rdata.len() * 4).unwrap();
        let mut ds1 = ctx.alloc_device_bytes(pr2d.spectrum_len() * 8).unwrap();
        let ds2 = ctx.alloc_device_bytes(pr2d.spectrum_len() * 8).unwrap();
        let mut sr = ctx.alloc_device_bytes(pr2d.scratch_bytes(1)).unwrap();
        dr.copy_from_host(&rdata).unwrap();
        pr2d.forward_device(&dr, &mut ds1, &mut sr, 1, &flight)
            .unwrap();
        let cap_r2 = pr2d.capture_forward_graph(&dr, &ds2, &sr, 1).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_r2.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&ds1, pr2d.spectrum_len() * 2),
            read_u32(&ds2, pr2d.spectrum_len() * 2),
            "2D RFFT HipGraph must be bit-identical"
        );
    }
    {
        let p3d = HipFftPlan3D::<f32>::new(16, 16, 16).unwrap();
        let data: Vec<[f32; 2]> = deterministic_complex64(16 * 16 * 16, 3303)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d1 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut d2 = ctx.alloc_device_bytes(data.len() * 8).unwrap();
        let mut scr = ctx.alloc_device_bytes(p3d.scratch_bytes(1)).unwrap();
        d1.copy_from_host(&data).unwrap();
        d2.copy_from_host(&data).unwrap();
        p3d.process_device(
            &mut d1,
            &mut scr,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &flight,
        )
        .unwrap();
        let cap = p3d
            .capture_device_graph(
                &d2,
                &scr,
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        assert!(cap.node_count() >= 5);
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d1, data.len() * 2),
            read_u32(&d2, data.len() * 2),
            "3D FFT HipGraph must be bit-identical"
        );
    }

    // 4. Convolver, STFT, Torus 2T, TorusNd 3T, APFT, NUFFT 1D/2D VRAM-resident + HipGraph
    {
        let ker: Vec<f32> = deterministic_real64(45, 3401)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let sig: Vec<f32> = deterministic_real64(1024, 3402)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let conv = HipConvolver::<f32>::new(&ker, Some(128)).unwrap();
        let full_len = sig.len() + ker.len() - 1;
        let host_ref = conv
            .convolve_with(&sig, ConvolveMode::Full, &mut ws)
            .unwrap();
        let mut d_in = ctx.alloc_device_bytes(sig.len() * 4).unwrap();
        let mut d_out1 = ctx.alloc_device_bytes(full_len * 4).unwrap();
        let d_out2 = ctx.alloc_device_bytes(full_len * 4).unwrap();
        let mut d_scr = ctx
            .alloc_device_bytes(conv.device_scratch_bytes(sig.len()))
            .unwrap();
        d_in.copy_from_host(&sig).unwrap();
        conv.convolve_full_device(&d_in, sig.len(), &mut d_out1, &mut d_scr, &flight)
            .unwrap();
        let cap = conv
            .capture_convolve_graph(&d_in, sig.len(), &d_out2, &d_scr)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_out1, full_len),
            read_u32(&d_out2, full_len),
            "HipConvolver HipGraph must be bit-identical"
        );
        let mut o1 = vec![0.0f32; full_len];
        d_out1.copy_to_host(&mut o1).unwrap();
        assert_eq!(o1, host_ref);
    }
    {
        let opts = StftOptions::new(256, 64)
            .with_nfft(512)
            .with_window(Window::Hann);
        let stft = HipStftPlan::<f32>::new(opts).unwrap();
        let sig: Vec<f32> = deterministic_real64(1500, 3403)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let host_rep = stft.stft_with(&sig, 48_000.0, &mut ws).unwrap();
        let mut d_in = ctx.alloc_device_bytes(sig.len() * 4).unwrap();
        let mut d_out1 = ctx.alloc_device_bytes(host_rep.frames.len() * 8).unwrap();
        let d_out2 = ctx.alloc_device_bytes(host_rep.frames.len() * 8).unwrap();
        let mut d_scr = ctx
            .alloc_device_bytes(stft.stft_scratch_bytes(sig.len()))
            .unwrap();
        d_in.copy_from_host(&sig).unwrap();
        stft.stft_device(&d_in, sig.len(), &mut d_out1, &mut d_scr, &flight)
            .unwrap();
        let cap = stft
            .capture_stft_graph(&d_in, sig.len(), &d_out2, &d_scr)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_out1, host_rep.frames.len() * 2),
            read_u32(&d_out2, host_rep.frames.len() * 2),
            "HipStftPlan HipGraph must be bit-identical"
        );
        let mut o1 = vec![[0.0f32; 2]; host_rep.frames.len()];
        d_out1.copy_to_host(&mut o1).unwrap();
        assert_eq!(o1, c32_to_pairs(&host_rep.frames));

        // VRAM-resident ISTFT
        let mut d_rec = ctx.alloc_device_bytes(sig.len() * 4).unwrap();
        let mut d_iscr = ctx
            .alloc_device_bytes(stft.istft_scratch_bytes(host_rep.num_frames))
            .unwrap();
        stft.istft_device(
            &d_out1,
            host_rep.num_frames,
            &mut d_rec,
            sig.len(),
            &mut d_iscr,
            &flight,
        )
        .unwrap();
        let mut rec = vec![0.0f32; sig.len()];
        d_rec.copy_to_host(&mut rec).unwrap();
        let host_rec = stft.istft_with(&host_rep, None, &mut ws).unwrap();
        assert_eq!(rec, host_rec);
    }
    {
        // Torus 2T + TorusNd 3T VRAM-resident & HipGraph bit-identical
        let cfg = TorusConfig::two_tone(1e9, 7, 1.01e9, 5, TorusTruncation::Diamond);
        let tp = HipTorusPlan::<f32>::new(cfg).unwrap();
        let batch = 8usize;
        let mut spec: Vec<[f32; 2]> = deterministic_complex64(batch * tp.num_tones(), 3404)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        for b in 0..batch {
            spec[b * tp.num_tones()][1] = 0.0;
        }
        let mut d_sp = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let mut d_tm1 = ctx
            .alloc_device_bytes(batch * tp.num_samples() * 4)
            .unwrap();
        let d_tm2 = ctx
            .alloc_device_bytes(batch * tp.num_samples() * 4)
            .unwrap();
        let mut d_sc = ctx.alloc_device_bytes(tp.scratch_bytes(batch)).unwrap();
        d_sp.copy_from_host(&spec).unwrap();
        tp.ifft_real_batch_device(&d_sp, &mut d_tm1, &mut d_sc, batch, &flight)
            .unwrap();
        let cap_i = tp.capture_ifft_graph(&d_sp, &d_tm2, &d_sc, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_i.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_tm1, batch * tp.num_samples()),
            read_u32(&d_tm2, batch * tp.num_samples()),
            "HipTorusPlan ifft HipGraph must be bit-identical"
        );

        let mut d_so1 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let d_so2 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        tp.fft_real_batch_device(&d_tm1, &mut d_so1, &mut d_sc, batch, &flight)
            .unwrap();
        let cap_f = tp.capture_fft_graph(&d_tm1, &d_so2, &d_sc, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_f.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_so1, spec.len() * 2),
            read_u32(&d_so2, spec.len() * 2),
            "HipTorusPlan fft HipGraph must be bit-identical"
        );

        // 3-tone TorusNd
        let cfg3 = TorusConfigNd::new(
            vec![1e9, 1.05e9, 10e6],
            vec![3, 2, 2],
            TorusTruncation::Diamond,
        );
        let tp3 = HipTorusPlanNd::<f32>::new(cfg3).unwrap();
        let mut spec3: Vec<[f32; 2]> = deterministic_complex64(4 * tp3.num_tones(), 3405)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        for b in 0..4 {
            spec3[b * tp3.num_tones()][1] = 0.0;
        }
        let mut d_sp3 = ctx.alloc_device_bytes(spec3.len() * 8).unwrap();
        let mut d_tm3_1 = ctx.alloc_device_bytes(4 * tp3.num_samples() * 4).unwrap();
        let d_tm3_2 = ctx.alloc_device_bytes(4 * tp3.num_samples() * 4).unwrap();
        let mut d_sc3 = ctx.alloc_device_bytes(tp3.scratch_bytes(4)).unwrap();
        d_sp3.copy_from_host(&spec3).unwrap();
        tp3.ifft_real_batch_device(&d_sp3, &mut d_tm3_1, &mut d_sc3, 4, &flight)
            .unwrap();
        let cap3 = tp3.capture_ifft_graph(&d_sp3, &d_tm3_2, &d_sc3, 4).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap3.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_tm3_1, 4 * tp3.num_samples()),
            read_u32(&d_tm3_2, 4 * tp3.num_samples()),
            "HipTorusPlanNd HipGraph must be bit-identical"
        );
    }
    {
        // APFT VRAM-resident + HipGraph bit-identical
        let freqs = [0.0, 1e6, 2e6, 2.4e9, 2.401e9];
        let apft = HipApftPlan::<f32>::new(&freqs).unwrap();
        let batch = 32usize;
        let mut spec: Vec<[f32; 2]> = deterministic_complex64(batch * apft.num_tones(), 3406)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        for b in 0..batch {
            spec[b * apft.num_tones()][1] = 0.0;
        }
        let mut d_sp = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let mut d_t1 = ctx
            .alloc_device_bytes(batch * apft.num_samples() * 4)
            .unwrap();
        let d_t2 = ctx
            .alloc_device_bytes(batch * apft.num_samples() * 4)
            .unwrap();
        d_sp.copy_from_host(&spec).unwrap();
        apft.inverse_real_batch_device(&d_sp, &mut d_t1, batch, &flight)
            .unwrap();
        let cap_i = apft.capture_inverse_graph(&d_sp, &d_t2, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_i.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_t1, batch * apft.num_samples()),
            read_u32(&d_t2, batch * apft.num_samples()),
            "HipApftPlan inverse HipGraph must be bit-identical"
        );

        let mut d_f1 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        let d_f2 = ctx.alloc_device_bytes(spec.len() * 8).unwrap();
        apft.forward_real_batch_device(&d_t1, &mut d_f1, batch, &flight)
            .unwrap();
        let cap_f = apft.capture_forward_graph(&d_t1, &d_f2, batch).unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap_f.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_f1, spec.len() * 2),
            read_u32(&d_f2, spec.len() * 2),
            "HipApftPlan forward HipGraph must be bit-identical"
        );
    }
    {
        // NUFFT 1D & 2D VRAM-resident + HipGraph (Type 1 & Type 2)
        let n_pts = 128usize;
        let x1: Vec<f64> = deterministic_real64(n_pts, 3501)
            .into_iter()
            .map(|v| v * std::f64::consts::PI)
            .collect();
        let x2: Vec<f64> = deterministic_real64(n_pts, 3502)
            .into_iter()
            .map(|v| v * std::f64::consts::PI)
            .collect();
        let c32: Vec<[f32; 2]> = deterministic_complex64(n_pts, 3503)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();

        let p1 = HipNufftPlan1D::<f32>::new(64, -1).unwrap();
        let m1_in: Vec<[f32; 2]> = deterministic_complex64(64, 3504)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d_x1 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_c = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_m = ctx.alloc_device_bytes(64 * 8).unwrap();
        let mut d_o1 = ctx.alloc_device_bytes(64 * 8).unwrap();
        let d_o2 = ctx.alloc_device_bytes(64 * 8).unwrap();
        let mut d_s = ctx.alloc_device_bytes(p1.device_scratch_bytes()).unwrap();
        d_x1.copy_from_host(&x1).unwrap();
        d_c.copy_from_host(&c32).unwrap();
        d_m.copy_from_host(&m1_in).unwrap();

        p1.type1_device(&d_x1, &d_c, n_pts, &mut d_o1, &mut d_s, &flight)
            .unwrap();
        let cap1 = p1
            .capture_type1_graph(&d_x1, &d_c, n_pts, &d_o2, &d_s)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap1.launch_and_sync(&flight).unwrap() };
        let mut h1 = vec![[0.0f32; 2]; 64];
        let mut h2 = vec![[0.0f32; 2]; 64];
        d_o1.copy_to_host(&mut h1).unwrap();
        d_o2.copy_to_host(&mut h2).unwrap();
        let h1_64: Vec<Complex64> = h1
            .iter()
            .map(|&[r, i]| Complex64::new(r as f64, i as f64))
            .collect();
        let h2_32: Vec<Complex32> = h2.iter().map(|&[r, i]| Complex32::new(r, i)).collect();
        assert!(rel_l2_c32(&h2_32, &h1_64) < 1e-6);

        let mut d_t2_1 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let d_t2_2 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        p1.type2_device(&d_m, &d_x1, n_pts, &mut d_t2_1, &mut d_s, &flight)
            .unwrap();
        let cap2 = p1
            .capture_type2_graph(&d_m, &d_x1, n_pts, &d_t2_2, &d_s)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap2.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_t2_1, n_pts * 2),
            read_u32(&d_t2_2, n_pts * 2),
            "NUFFT 1D Type-2 HipGraph must be bit-identical"
        );

        // 2D NUFFT Type-2 HipGraph bit-identical
        let p2 = HipNufftPlan2D::<f32>::new(16, 16, -1).unwrap();
        let m2_in: Vec<[f32; 2]> = deterministic_complex64(256, 3505)
            .into_iter()
            .map(|z| [z.re as f32, z.im as f32])
            .collect();
        let mut d_x2 = ctx.alloc_device_bytes(n_pts * 8).unwrap();
        let mut d_m2 = ctx.alloc_device_bytes(256 * 8).unwrap();
        let mut d_s2 = ctx.alloc_device_bytes(p2.device_scratch_bytes()).unwrap();
        d_x2.copy_from_host(&x2).unwrap();
        d_m2.copy_from_host(&m2_in).unwrap();
        p2.type2_device(&d_m2, &d_x1, &d_x2, n_pts, &mut d_t2_1, &mut d_s2, &flight)
            .unwrap();
        let cap2_2d = p2
            .capture_type2_graph(&d_m2, &d_x1, &d_x2, n_pts, &d_t2_2, &d_s2)
            .unwrap();
        // SAFETY: buffers live through sync.
        unsafe { cap2_2d.launch_and_sync(&flight).unwrap() };
        assert_eq!(
            read_u32(&d_t2_1, n_pts * 2),
            read_u32(&d_t2_2, n_pts * 2),
            "NUFFT 2D Type-2 HipGraph must be bit-identical"
        );
    }
}

#[test]
fn hip_triple_buffered_streaming_parity() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // 1. 1D FFT streaming (f32 and ds64)
    {
        let n = 1024usize;
        let batch = 32usize;
        let plan = HipFftPlan::<f64>::new(n).unwrap();
        let orig = deterministic_complex64(batch * n, 4101);
        let mut ref_out = orig.clone();
        plan.forward_batch_with(&mut ref_out, &mut ws).unwrap();

        let mut stream_out = orig.clone();
        let tel = plan
            .forward_batch_streaming_with(&mut stream_out, 8, &mut ws)
            .unwrap();
        assert_eq!(tel.batches, 4);
        assert!(tel.total_h2d_bytes > 0 && tel.total_d2h_bytes > 0);
        assert!(rel_l2_c64(&stream_out, &ref_out) < 1e-13);

        let tel_inv = plan
            .inverse_normalized_batch_streaming_with(&mut stream_out, 8, &mut ws)
            .unwrap();
        assert_eq!(tel_inv.batches, 4);
        assert!(rel_l2_c64(&stream_out, &orig) < 1e-11);
    }

    // 2. RFFT / IRFFT streaming
    {
        let n = 2048usize;
        let batch = 24usize;
        let plan = HipRfftPlan::<f64>::new(n).unwrap();
        let sig = deterministic_real64(batch * n, 4102);
        let mut ref_spec = vec![Complex64::new(0.0, 0.0); batch * plan.spectrum_len()];
        let mut stream_spec = vec![Complex64::new(0.0, 0.0); batch * plan.spectrum_len()];
        plan.forward_batch_with(&sig, &mut ref_spec, &mut ws)
            .unwrap();
        let tel = plan
            .forward_batch_streaming_with(&sig, &mut stream_spec, 6, &mut ws)
            .unwrap();
        assert_eq!(tel.batches, 4);
        assert!(rel_l2_c64(&stream_spec, &ref_spec) < 1e-13);

        let mut rt = vec![0.0_f64; batch * n];
        let tel_inv = plan
            .inverse_normalized_batch_streaming_with(&stream_spec, &mut rt, 6, &mut ws)
            .unwrap();
        assert_eq!(tel_inv.batches, 4);
        assert!(rel_l2_f64(&rt, &sig) < 1e-11);
    }

    // 3. Convolver streaming
    {
        let ker = deterministic_real64(63, 4103);
        let sig = deterministic_real64(8000, 4104);
        let conv = HipConvolver::<f64>::new(&ker, Some(128)).unwrap();
        for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
            let ref_out = conv.convolve_with(&sig, mode, &mut ws).unwrap();
            let (stream_out, tel) = conv
                .convolve_streaming_with(&sig, mode, 16, &mut ws)
                .unwrap();
            assert!(tel.batches >= 4);
            assert!(rel_l2_f64(&stream_out, &ref_out) < 1e-12);
        }
    }

    // 4. STFT streaming (centered and uncentered)
    {
        let sig = deterministic_real64(12_000, 4105);
        for center in [true, false] {
            let opts = StftOptions::new(256, 64)
                .with_nfft(512)
                .with_window(Window::Hann)
                .with_center(center);
            let stft = HipStftPlan::<f64>::new(opts).unwrap();
            let ref_rep = stft.stft_with(&sig, 48_000.0, &mut ws).unwrap();
            let (stream_rep, tel) = stft
                .stft_streaming_with(&sig, 48_000.0, 40, &mut ws)
                .unwrap();
            assert!(tel.batches >= 4);
            assert_eq!(stream_rep.num_frames, ref_rep.num_frames);
            assert_eq!(stream_rep.freq_bins, ref_rep.freq_bins);
            assert!(rel_l2_c64(&stream_rep.frames, &ref_rep.frames) < 1e-13);
        }
    }

    // 5. APFT streaming
    {
        let freqs = [0.0, 1e3, 1.0001e6, 2.412e9, 4.824e9];
        let apft = HipApftPlan::<f64>::new(&freqs).unwrap();
        let batch = 64usize;
        let mut spec = deterministic_complex64(batch * apft.num_tones(), 4106);
        for b in 0..batch {
            spec[b * apft.num_tones()].im = 0.0;
        }
        let mut time_ref = vec![0.0_f64; batch * apft.num_samples()];
        let mut time_stream = vec![0.0_f64; batch * apft.num_samples()];
        apft.inverse_real_batch_with(&spec, &mut time_ref, &mut ws)
            .unwrap();
        let tel_i = apft
            .inverse_real_batch_streaming_with(&spec, &mut time_stream, 16, &mut ws)
            .unwrap();
        assert_eq!(tel_i.batches, 4);
        assert!(rel_l2_f64(&time_stream, &time_ref) < 1e-13);

        let mut spec_back = vec![Complex64::new(0.0, 0.0); batch * apft.num_tones()];
        let tel_f = apft
            .forward_real_batch_streaming_with(&time_stream, &mut spec_back, 16, &mut ws)
            .unwrap();
        assert_eq!(tel_f.batches, 4);
        assert!(rel_l2_c64(&spec_back, &spec) < 1e-12);
    }
}

fn rel_l2_f32(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - y;
        num += d * d;
        den += y * y;
    }
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn hip_dct_dst_1d_and_2d_all_types_accuracy() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipDctPlan::<f64>::new(16, DctType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipDstPlan::<f64>::new(16, DstType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipDctPlan2D::<f64>::new(8, 8, DctType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipDstPlan2D::<f64>::new(8, 8, DstType::Type2, DctNorm::Ortho),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).unwrap();
    let flight = ctx.create_flight().unwrap();

    // 1D DCT Types I-IV across even, odd, small, and power-of-2 sizes (f32, ds_float2, NativeFp64)
    for &dct_type in &[
        DctType::Type1,
        DctType::Type2,
        DctType::Type3,
        DctType::Type4,
    ] {
        for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
            for &n in &[2usize, 15, 16, 37, 64, 256] {
                let x = deterministic_real64(n, (5000 + n) as u64);
                let cpu = DctPlan::<f64>::new(n, dct_type, norm).unwrap();
                let cpu_out = cpu.process(&x).unwrap();

                // f64 Auto (ds_float2 on RDNA 4)
                let gpu_ds = HipDctPlan::<f64>::new(n, dct_type, norm).unwrap();
                let mut ds_out = vec![0.0_f64; n];
                gpu_ds.process_batch_with(&x, &mut ds_out, &mut ws).unwrap();
                let e_ds = rel_l2_f64(&ds_out, &cpu_out);
                assert!(
                    e_ds < 1e-13,
                    "HipDctPlan ds {dct_type:?} {norm:?} n={n}: rel_l2={e_ds:.3e}"
                );

                // f32
                let gpu_f32 = HipDctPlan::<f32>::new(n, dct_type, norm).unwrap();
                let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let mut out32 = vec![0.0_f32; n];
                gpu_f32
                    .process_batch_with(&x32, &mut out32, &mut ws)
                    .unwrap();
                let e_32 = rel_l2_f32(&out32, &cpu_out);
                assert!(
                    e_32 < 2e-6,
                    "HipDctPlan f32 {dct_type:?} {norm:?} n={n}: rel_l2={e_32:.3e}"
                );

                // Explicit NativeFp64 on selected sizes
                if matches!(n, 15 | 64) {
                    let gpu_f64 = HipDctPlan::<f64>::with_precision(
                        n,
                        dct_type,
                        norm,
                        HipFftPrecision::NativeFp64,
                    )
                    .unwrap();
                    assert!(gpu_f64.uses_native_fp64());
                    let mut out64 = vec![0.0_f64; n];
                    gpu_f64.process_batch_with(&x, &mut out64, &mut ws).unwrap();
                    let e_64 = rel_l2_f64(&out64, &cpu_out);
                    assert!(
                        e_64 < 1e-14,
                        "HipDctPlan f64 {dct_type:?} {norm:?} n={n}: rel_l2={e_64:.3e}"
                    );
                }
            }
        }
    }

    // 1D DST Types I-IV across even, odd, and power-of-2 sizes
    for &dst_type in &[
        DstType::Type1,
        DstType::Type2,
        DstType::Type3,
        DstType::Type4,
    ] {
        for &norm in &[DctNorm::Unnormalized, DctNorm::Ortho] {
            for &n in &[1usize, 15, 16, 37, 64, 256] {
                let x = deterministic_real64(n, (6000 + n) as u64);
                let cpu = DstPlan::<f64>::new(n, dst_type, norm).unwrap();
                let cpu_out = cpu.process(&x).unwrap();

                let gpu_ds = HipDstPlan::<f64>::new(n, dst_type, norm).unwrap();
                let mut ds_out = vec![0.0_f64; n];
                gpu_ds.process_batch_with(&x, &mut ds_out, &mut ws).unwrap();
                let e_ds = rel_l2_f64(&ds_out, &cpu_out);
                assert!(
                    e_ds < 1e-13,
                    "HipDstPlan ds {dst_type:?} {norm:?} n={n}: rel_l2={e_ds:.3e}"
                );

                let gpu_f32 = HipDstPlan::<f32>::new(n, dst_type, norm).unwrap();
                let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                let mut out32 = vec![0.0_f32; n];
                gpu_f32
                    .process_batch_with(&x32, &mut out32, &mut ws)
                    .unwrap();
                let e_32 = rel_l2_f32(&out32, &cpu_out);
                assert!(
                    e_32 < 2e-6,
                    "HipDstPlan f32 {dst_type:?} {norm:?} n={n}: rel_l2={e_32:.3e}"
                );

                if matches!(n, 15 | 64) {
                    let gpu_f64 = HipDstPlan::<f64>::with_precision(
                        n,
                        dst_type,
                        norm,
                        HipFftPrecision::NativeFp64,
                    )
                    .unwrap();
                    let mut out64 = vec![0.0_f64; n];
                    gpu_f64.process_batch_with(&x, &mut out64, &mut ws).unwrap();
                    let e_64 = rel_l2_f64(&out64, &cpu_out);
                    assert!(
                        e_64 < 1e-14,
                        "HipDstPlan f64 {dst_type:?} {norm:?} n={n}: rel_l2={e_64:.3e}"
                    );
                }
            }
        }
    }

    // 2D DCT & DST Types I-IV + VRAM-resident process_device + capture_device_graph parity
    for &(r, c) in &[(16usize, 24usize), (15, 17), (32, 32)] {
        let x = deterministic_real64(r * c, (7000 + r * 31 + c) as u64);
        for &dct_type in &[
            DctType::Type1,
            DctType::Type2,
            DctType::Type3,
            DctType::Type4,
        ] {
            let cpu = DctPlan2D::<f64>::new(r, c, dct_type, DctNorm::Ortho).unwrap();
            let cpu_out = cpu.process(&x).unwrap();

            let gpu = HipDctPlan2D::<f64>::new(r, c, dct_type, DctNorm::Ortho).unwrap();
            let mut gpu_out = vec![0.0_f64; r * c];
            gpu.process_batch_with(&x, &mut gpu_out, &mut ws).unwrap();
            let e = rel_l2_f64(&gpu_out, &cpu_out);
            assert!(e < 1e-13, "HipDctPlan2D {dct_type:?} {r}x{c}: {e:.3e}");
        }
        for &dst_type in &[
            DstType::Type1,
            DstType::Type2,
            DstType::Type3,
            DstType::Type4,
        ] {
            let cpu = DstPlan2D::<f64>::new(r, c, dst_type, DctNorm::Ortho).unwrap();
            let cpu_out = cpu.process(&x).unwrap();

            let gpu = HipDstPlan2D::<f64>::new(r, c, dst_type, DctNorm::Ortho).unwrap();
            let mut gpu_out = vec![0.0_f64; r * c];
            gpu.process_batch_with(&x, &mut gpu_out, &mut ws).unwrap();
            let e = rel_l2_f64(&gpu_out, &cpu_out);
            assert!(e < 1e-13, "HipDstPlan2D {dst_type:?} {r}x{c}: {e:.3e}");
        }
    }

    // VRAM-resident HipDctPlan2D::process_device + capture_device_graph bit-identical check
    let dct2d = HipDctPlan2D::<f32>::new(32, 32, DctType::Type2, DctNorm::Ortho).unwrap();
    let x32: Vec<f32> = deterministic_real64(4 * 32 * 32, 7101)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let mut d_in = ctx.alloc_device_bytes(x32.len() * 4).unwrap();
    let mut d_o1 = ctx.alloc_device_bytes(x32.len() * 4).unwrap();
    let d_o2 = ctx.alloc_device_bytes(x32.len() * 4).unwrap();
    let mut d_sc = ctx.alloc_device_bytes(dct2d.scratch_bytes(4)).unwrap();
    d_in.copy_from_host(&x32).unwrap();
    dct2d
        .process_device(&d_in, &mut d_o1, &mut d_sc, 4, &flight)
        .unwrap();
    let cap = dct2d.capture_device_graph(&d_in, &d_o2, &d_sc, 4).unwrap();
    assert_eq!(cap.uses_graph(), ctx.supports_graphs());
    // SAFETY: buffers stay live through sync.
    unsafe { cap.launch_and_sync(&flight).unwrap() };
    let mut h1 = vec![0u32; x32.len()];
    let mut h2 = vec![0u32; x32.len()];
    d_o1.copy_to_host(&mut h1).unwrap();
    d_o2.copy_to_host(&mut h2).unwrap();
    assert_eq!(h1, h2, "HipDctPlan2D captured graph must be bit-identical");
}

#[test]
fn hip_fft_graph_liveness_aliasing_and_replay_latency() {
    let _g = GPU_CAPTURE_RW.write().unwrap();
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipFftGraph::new(),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };
    let flight = ctx.create_flight().unwrap();
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // Multi-stage round-trip DAG exercising transient liveness aliasing:
    //   in_real -> [RFFT] -> t_spec -> [IRFFT norm] -> t_mid -> [DCT-II ortho] -> t_dct -> [DCT-III ortho] -> out_real
    // Because `t_spec` is dead before `t_dct` is born and auto-scratches are disjoint per step,
    // `peak_bytes < unaliased_bytes` (strict positive VRAM savings!).
    let n = 1024usize;
    let batch = 8usize;
    let rfft = HipRfftPlan::<f32>::new(n).unwrap();
    let dct_fwd = HipDctPlan::<f32>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
    let dct_inv = HipDctPlan::<f32>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();

    let host_in: Vec<f32> = deterministic_real64(batch * n, 8101)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let mut dev_in = ctx.alloc_device_bytes(batch * n * 4).unwrap();
    let dev_out = ctx.alloc_device_bytes(batch * n * 4).unwrap();
    dev_in.copy_from_host(&host_in).unwrap();

    let mut graph = HipFftGraph::with_context(ctx);
    let t_spec = graph
        .alloc_transient(batch * rfft.spectrum_len() * 8)
        .unwrap();
    let t_mid = graph.alloc_transient(batch * n * 4).unwrap();
    let t_dct = graph.alloc_transient(batch * n * 4).unwrap();

    rfft.encode_forward_device(&dev_in, t_spec, HipGraphScratch::Auto, batch, &mut graph)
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
    dct_fwd
        .encode_device(t_mid, t_dct, HipGraphScratch::Auto, batch, &mut graph)
        .unwrap();
    dct_inv
        .encode_device(t_dct, &dev_out, HipGraphScratch::Auto, batch, &mut graph)
        .unwrap();

    let mem_plan = graph.transient_memory_plan();
    assert_eq!(graph.pass_count(), 4);
    assert!(
        mem_plan.savings_bytes() > 0 && mem_plan.peak_bytes() < mem_plan.unaliased_bytes(),
        "HipFftGraph must alias non-overlapping transients: peak={} unaliased={}",
        mem_plan.peak_bytes(),
        mem_plan.unaliased_bytes()
    );

    let arena = ctx.alloc_device_bytes(mem_plan.peak_bytes()).unwrap();
    let prepared = graph.prepare_with_arena(&arena).unwrap();
    assert_eq!(prepared.uses_graph(), ctx.supports_graphs());
    assert!(prepared.node_count() >= 8);
    prepared.upload(&flight).unwrap();

    // Warm up + verify round-trip accuracy
    // SAFETY: `graph`, `arena`, `dev_in`, `dev_out` stay live and exclusive through sync.
    unsafe { prepared.launch_and_sync(&flight).unwrap() };
    let mut host_out = vec![0.0_f32; batch * n];
    dev_out.copy_to_host(&mut host_out).unwrap();
    let ref64: Vec<f64> = host_in.iter().map(|&v| v as f64).collect();
    let err = rel_l2_f32(&host_out, &ref64);
    assert!(
        err < 2e-6,
        "HipFftGraph RFFT->IRFFT->DCT2->DCT3 round-trip error {err:.3e}"
    );

    // Also verify execute_with_workspace matches bit-identically
    // SAFETY: Exclusive borrow of workspace & buffers during execution.
    unsafe { graph.execute_with_workspace(&mut ws).unwrap() };
    let mut host_ws = vec![0.0_f32; batch * n];
    dev_out.copy_to_host(&mut host_ws).unwrap();
    assert_eq!(host_out, host_ws);

    // Measure warm host-launch replay latency across 200 pipelined replays.
    let iters = 200usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        // SAFETY: Buffers stay live until `flight.synchronize()`.
        unsafe { prepared.launch(&flight).unwrap() };
    }
    let submit_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    flight.synchronize().unwrap();
    let total_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    eprintln!(
        "[HipFftGraph] 4-stage ({} nodes, peak={}B vs unaliased={}B, savings={}B): host_submit={submit_us:.2} us/replay, amortized_gpu={total_us:.2} us/replay",
        prepared.node_count(),
        mem_plan.peak_bytes(),
        mem_plan.unaliased_bytes(),
        mem_plan.savings_bytes(),
    );
}

#[test]
fn hip_large_pow2_4step_3step_2d_3d_accuracy() {
    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        return;
    };
    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // 1. All power-of-2 1D fast paths from Wave32Small (32..512) -> Wave32Lds (1024..4096)
    //    -> FourStepWave32 (8192..262144) -> ThreeStep (524288..4194304).
    for &n in &[
        32usize, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131_072, 262_144,
        524_288, 1_048_576, 2_097_152, 4_194_304,
    ] {
        let input = deterministic_complex64(n, 9000 + n as u64);
        let cpu = FftPlan::<f64>::new(n).unwrap();
        let mut cpu_fwd = input.clone();
        cpu.forward_in_place(&mut cpu_fwd).unwrap();

        // FP32
        let p32 = HipFftPlan::<f32>::new(n).unwrap();
        let mut g32: Vec<Complex32> = input
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        p32.forward_with(&mut g32, &mut ws).unwrap();
        let e32 = rel_l2_c32(&g32, &cpu_fwd);
        assert!(e32 < 2e-6, "FP32 1D pow2 len={n}: rel_l2={e32:.3e}");
        p32.inverse_normalized_with(&mut g32, &mut ws).unwrap();
        assert!(
            rel_l2_c32(&g32, &input) < 2e-6,
            "FP32 1D pow2 round-trip len={n}"
        );

        // ds_float2 (Auto on RDNA 4) up to 1M (keeps individual GPU test dispatches < 50ms)
        if n <= 1_048_576 {
            let p64 = HipFftPlan::<f64>::new(n).unwrap();
            let mut g64 = input.clone();
            p64.forward_with(&mut g64, &mut ws).unwrap();
            let e64 = rel_l2_c64(&g64, &cpu_fwd);
            assert!(e64 < 1e-13, "ds_float2 1D pow2 len={n}: rel_l2={e64:.3e}");
            p64.inverse_normalized_with(&mut g64, &mut ws).unwrap();
            assert!(
                rel_l2_c64(&g64, &input) < 1e-13,
                "ds_float2 1D pow2 round-trip len={n}"
            );
        }
    }

    // 2. All fused single-pass RFFT/IRFFT power-of-2 sizes (N = 64..8192)
    for &n in &[64usize, 128, 256, 512, 1024, 2048, 4096, 8192] {
        let batch = 11usize; // non-multiple of ffts_per_blk to exercise partial-block tail guards!
        let x = deterministic_real64(batch * n, 9200 + n as u64);
        let cpu = RfftPlan::<f64>::new(n).unwrap();
        let mut cpu_spec = Vec::with_capacity(batch * cpu.spectrum_len());
        for b in 0..batch {
            cpu_spec.extend(cpu.forward(&x[b * n..(b + 1) * n]).unwrap());
        }

        let r32 = HipRfftPlan::<f32>::new(n).unwrap();
        assert!(r32.uses_fused_lds(), "FP32 RFFT len={n} must be fused LDS");
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut s32 = vec![Complex32::new(0.0, 0.0); batch * r32.spectrum_len()];
        r32.forward_batch_with(&x32, &mut s32, &mut ws).unwrap();
        assert!(
            rel_l2_c32(&s32, &cpu_spec) < 1e-6,
            "FP32 fused RFFT len={n} batch={batch}"
        );
        let mut rt32 = vec![0.0_f32; batch * n];
        r32.inverse_normalized_batch_with(&s32, &mut rt32, &mut ws)
            .unwrap();
        assert!(
            rel_l2_f32(&rt32, &x) < 1e-6,
            "FP32 fused IRFFT len={n} batch={batch}"
        );

        let r64 = HipRfftPlan::<f64>::new(n).unwrap();
        if n <= 4096 {
            assert!(
                r64.uses_fused_lds(),
                "ds_float2 RFFT len={n} must be fused LDS"
            );
        }
        let mut s64 = vec![Complex64::new(0.0, 0.0); batch * r64.spectrum_len()];
        r64.forward_batch_with(&x, &mut s64, &mut ws).unwrap();
        assert!(
            rel_l2_c64(&s64, &cpu_spec) < 1e-13,
            "ds_float2 fused RFFT len={n} batch={batch}"
        );
        let mut rt64 = vec![0.0_f64; batch * n];
        r64.inverse_normalized_batch_with(&s64, &mut rt64, &mut ws)
            .unwrap();
        assert!(
            rel_l2_f64(&rt64, &x) < 1e-13,
            "ds_float2 fused IRFFT len={n} batch={batch}"
        );
    }

    // 3. Single-pass 2D LDS (32x32, 64x64) + zero-transpose 2D (128x128, 256x256, 512x512)
    for &(r, c) in &[
        (32usize, 32usize),
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 512),
    ] {
        let data = deterministic_complex64(r * c, (9400 + r) as u64);
        let cpu2 = FftPlan2D::<f64>::new(r, c).unwrap();
        let mut cpu_out = data.clone();
        cpu2.forward_in_place(&mut cpu_out).unwrap();

        let p32 = HipFftPlan2D::<f32>::new(r, c).unwrap();
        assert_eq!(p32.scratch_bytes(1), 0, "FP32 {r}x{c} must need 0 scratch");
        let mut g32: Vec<Complex32> = data
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        p32.forward_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &cpu_out) < 2e-6, "FP32 2D {r}x{c}");
        p32.inverse_normalized_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &data) < 2e-6, "FP32 2D rt {r}x{c}");

        let p64 = HipFftPlan2D::<f64>::new(r, c).unwrap();
        assert_eq!(p64.scratch_bytes(1), 0, "ds {r}x{c} must need 0 scratch");
        let mut g64 = data.clone();
        p64.forward_with(&mut g64, &mut ws).unwrap();
        assert!(rel_l2_c64(&g64, &cpu_out) < 1e-13, "ds 2D {r}x{c}");

        // Zero-transpose 2D RFFT/IRFFT
        if r <= 256 {
            let rdata = deterministic_real64(r * c, (9500 + r) as u64);
            let cpu_r2 = RfftPlan2D::<f64>::new(r, c).unwrap();
            let cpu_rs = cpu_r2.forward(&rdata).unwrap();
            let gpu_r2 = HipRfftPlan2D::<f64>::new(r, c).unwrap();
            let mut gpu_rs = vec![Complex64::new(0.0, 0.0); gpu_r2.spectrum_len()];
            gpu_r2.forward_with(&rdata, &mut gpu_rs, &mut ws).unwrap();
            assert!(rel_l2_c64(&gpu_rs, &cpu_rs) < 1e-13, "ds 2D RFFT {r}x{c}");
            let mut rrt = vec![0.0_f64; r * c];
            gpu_r2
                .inverse_normalized_with(&gpu_rs, &mut rrt, &mut ws)
                .unwrap();
            assert!(rel_l2_f64(&rrt, &rdata) < 1e-13, "ds 2D IRFFT {r}x{c}");
        }
    }

    // 4. Zero-transpose 3D FFT & RFFT (32^3, 64^3)
    for &(nx, ny, nz) in &[(32usize, 32usize, 32usize), (64, 64, 64)] {
        let data = deterministic_complex64(nx * ny * nz, (9600 + nx) as u64);
        let cpu3 = FftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut cpu_out = data.clone();
        cpu3.forward_in_place(&mut cpu_out).unwrap();

        let p32 = HipFftPlan3D::<f32>::new(nx, ny, nz).unwrap();
        assert_eq!(p32.scratch_bytes(1), 0, "FP32 {nx}^3 must need 0 scratch");
        let mut g32: Vec<Complex32> = data
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        p32.forward_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &cpu_out) < 2e-6, "FP32 3D {nx}^3");
        p32.inverse_normalized_with(&mut g32, &mut ws).unwrap();
        assert!(rel_l2_c32(&g32, &data) < 2e-6, "FP32 3D rt {nx}^3");

        let p64 = HipFftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        assert_eq!(p64.scratch_bytes(1), 0, "ds {nx}^3 must need 0 scratch");
        let mut g64 = data.clone();
        p64.forward_with(&mut g64, &mut ws).unwrap();
        assert!(rel_l2_c64(&g64, &cpu_out) < 1e-13, "ds 3D {nx}^3");

        let rdata = deterministic_real64(nx * ny * nz, (9700 + nx) as u64);
        let cpu_r3 = RfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let cpu_rs = cpu_r3.forward(&rdata).unwrap();
        let gpu_r3 = HipRfftPlan3D::<f64>::new(nx, ny, nz).unwrap();
        let mut gpu_rs = vec![Complex64::new(0.0, 0.0); gpu_r3.spectrum_len()];
        gpu_r3.forward_with(&rdata, &mut gpu_rs, &mut ws).unwrap();
        assert!(rel_l2_c64(&gpu_rs, &cpu_rs) < 1e-13, "ds 3D RFFT {nx}^3");
        let mut rrt = vec![0.0_f64; nx * ny * nz];
        gpu_r3
            .inverse_normalized_with(&gpu_rs, &mut rrt, &mut ws)
            .unwrap();
        assert!(rel_l2_f64(&rrt, &rdata) < 1e-13, "ds 3D IRFFT {nx}^3");
    }
}

#[test]
fn hip_czt_channelizer_nufft_batched_type3_and_dsp_graph() {
    use furrier_core::{CztPlan, Direction, nufft1d3, nufft2d3, nufft3d3};
    use furrier_hip::{HipChannelizer, HipCztPlan, hip_nufft1d3, hip_nufft2d3, hip_nufft3d3};
    use furrier_spectral::{ChannelizerConfig, PolyphaseChannelizer, PolyphaseSynthesizer};

    let _g = GPU_CAPTURE_RW.read().unwrap();
    let Some(ctx) = require_hip() else {
        assert!(matches!(
            HipCztPlan::<f32>::zoom_fft(64, 32, 0.0, 0.25, true),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            HipChannelizer::<f32>::new(ChannelizerConfig::new(8)),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            hip_nufft1d3::<f32>(&[0.1], &[Complex32::new(1.0, 0.0)], &[0.5], -1),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            hip_nufft2d3::<f32>(
                &[0.1],
                &[0.2],
                &[Complex32::new(1.0, 0.0)],
                &[0.5],
                &[0.3],
                -1
            ),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        assert!(matches!(
            hip_nufft3d3::<f32>(
                &[0.1],
                &[0.2],
                &[0.3],
                &[Complex32::new(1.0, 0.0)],
                &[0.5],
                &[0.3],
                &[0.2],
                -1
            ),
            Err(HipFftError::Hip(HipError::Unavailable))
        ));
        return;
    };

    let mut ws = HipWorkspace::with_context(ctx).unwrap();

    // 1. HipCztPlan parity vs CPU CztPlan
    let sig_c = deterministic_complex64(128, 9801);
    let sig_r = deterministic_real64(128, 9802);
    let cpu_czt = CztPlan::<f64>::zoom_fft_hz(128, 48, 100.0, 220.0, 1000.0, true).unwrap();
    let ref_c = cpu_czt.process(&sig_c).unwrap();
    let ref_r = cpu_czt.process_real(&sig_r).unwrap();

    let hip_czt = HipCztPlan::<f64>::zoom_fft_hz(128, 48, 100.0, 220.0, 1000.0, true).unwrap();
    let got_c = hip_czt.process(&sig_c).unwrap();
    let got_r = hip_czt.process_real(&sig_r).unwrap();
    assert!(rel_l2_c64(&got_c, &ref_c) < 1e-11);
    assert!(rel_l2_c64(&got_r, &ref_r) < 1e-11);

    // 2. HipChannelizer parity vs CPU PolyphaseChannelizer & PolyphaseSynthesizer
    let cfg = ChannelizerConfig::new(8).with_taps_per_channel(12);
    let num_frames = 32usize;
    let total = num_frames * cfg.num_channels;
    let wb = deterministic_complex64(total, 9803);
    let mut cpu_ch = PolyphaseChannelizer::<f64>::new(cfg).unwrap();
    let mut cpu_sy = PolyphaseSynthesizer::<f64>::new(cfg).unwrap();
    let mut ref_ddc = vec![Complex64::new(0.0, 0.0); total];
    let mut ref_duc = vec![Complex64::new(0.0, 0.0); total];
    let mut cpu_ws = furrier_core::FftWorkspace::new();
    for f in 0..num_frames {
        let s = f * cfg.num_channels;
        let e = s + cfg.num_channels;
        cpu_ch
            .process_frame_with(&wb[s..e], &mut ref_ddc[s..e], &mut cpu_ws)
            .unwrap();
        cpu_sy
            .process_frame_with(&ref_ddc[s..e], &mut ref_duc[s..e], &mut cpu_ws)
            .unwrap();
    }

    let hip_ch = HipChannelizer::<f64>::new(cfg).unwrap();
    let got_ddc = hip_ch.analyze(&wb).unwrap();
    let got_duc = hip_ch.synthesize(&ref_ddc).unwrap();
    assert!(rel_l2_c64(&got_ddc, &ref_ddc) < 1e-11);
    assert!(rel_l2_c64(&got_duc, &ref_duc) < 1e-11);

    // 3. Batched 1D NUFFT & Type-3 (1D/2D/3D) parity
    let x1 = deterministic_real64(64, 9804);
    let y1 = deterministic_real64(64, 9805);
    let z1 = deterministic_real64(64, 9806);
    let s1 = deterministic_real64(32, 9807);
    let t1 = deterministic_real64(32, 9808);
    let u1 = deterministic_real64(32, 9809);
    let c1 = deterministic_complex64(64, 9810);

    let ref_1d3 = nufft1d3(&x1, &c1, &s1, Direction::Forward, 1e-12).unwrap();
    let got_1d3 = hip_nufft1d3::<f64>(&x1, &c1, &s1, -1).unwrap();
    assert!(rel_l2_c64(&got_1d3, &ref_1d3) < 1e-10);

    let ref_2d3 = nufft2d3(&x1, &y1, &c1, &s1, &t1, Direction::Forward, 1e-11).unwrap();
    let got_2d3 = hip_nufft2d3::<f64>(&x1, &y1, &c1, &s1, &t1, -1).unwrap();
    assert!(rel_l2_c64(&got_2d3, &ref_2d3) < 1e-9);

    let ref_3d3 = nufft3d3(&x1, &y1, &z1, &c1, &s1, &t1, &u1, Direction::Forward, 1e-10).unwrap();
    let got_3d3 = hip_nufft3d3::<f64>(&x1, &y1, &z1, &c1, &s1, &t1, &u1, -1).unwrap();
    assert!(rel_l2_c64(&got_3d3, &ref_3d3) < 1e-8);

    let nufft_b = HipNufftPlan1D::<f64>::new(32, -1).unwrap();
    let c_batch = deterministic_complex64(4 * 64, 9811);
    let got_b1 = nufft_b.type1_batched(&x1, &c_batch, 4).unwrap();
    for b in 0..4 {
        let single = nufft_b.type1(&x1, &c_batch[b * 64..(b + 1) * 64]).unwrap();
        assert!(rel_l2_c64(&got_b1[b * 32..(b + 1) * 32], &single) < 1e-11);
    }

    // 4. Composable HipFftGraph DSP chain
    let hip_ch32 = HipChannelizer::<f32>::new(cfg).unwrap();
    let hip_czt32 = HipCztPlan::<f32>::zoom_fft(num_frames, 16, -0.2, 0.2, true).unwrap();
    let hip_nufft32 = HipNufftPlan1D::<f32>::new(16, -1).unwrap();
    let hip_welch32 = HipWelchPlan::<f32>::new(WelchOptions::new(16).with_overlap(8)).unwrap();
    let hip_stft32 = HipStftPlan::<f32>::new(StftOptions::new(16, 8)).unwrap();
    let hip_conv32 = HipConvolver::<f32>::new(&[0.25_f32; 4], Some(32)).unwrap();

    let d_wb = ctx.alloc_device_bytes(total * 8).unwrap();
    let d_x = ctx.alloc_device_bytes(num_frames * 8).unwrap();
    let d_czt = ctx.alloc_device_bytes(cfg.num_channels * 16 * 8).unwrap();
    let d_nufft = ctx.alloc_device_bytes(cfg.num_channels * 16 * 8).unwrap();
    let d_welch = ctx.alloc_device_bytes(hip_welch32.bins() * 8).unwrap();
    let d_stft = ctx
        .alloc_device_bytes(hip_stft32.frame_count(num_frames) * hip_stft32.freq_bins() * 8)
        .unwrap();
    let d_conv = ctx.alloc_device_bytes((num_frames + 3) * 4).unwrap();

    let mut graph = HipFftGraph::with_context(ctx);
    let t_sub = graph.alloc_transient(total * 8).unwrap();
    let t_real = graph.alloc_transient(total * 4).unwrap();
    graph
        .encode_channelize(
            &hip_ch32,
            &d_wb,
            t_sub,
            HipGraphScratch::Auto,
            num_frames,
            true,
        )
        .unwrap();
    graph
        .encode_czt(
            &hip_czt32,
            t_sub,
            &d_czt,
            HipGraphScratch::Auto,
            cfg.num_channels,
        )
        .unwrap();
    graph
        .encode_nufft(
            &hip_nufft32,
            &d_x,
            t_sub,
            &d_nufft,
            HipGraphScratch::Auto,
            num_frames,
            cfg.num_channels,
        )
        .unwrap();
    graph
        .encode_complex_to_real::<f32>(t_sub, t_real, total, HipFftPrecision::Auto)
        .unwrap();
    graph
        .encode_welch(
            &hip_welch32,
            t_real,
            &d_welch,
            HipGraphScratch::Auto,
            num_frames,
            1000.0,
        )
        .unwrap();
    graph
        .encode_stft(
            &hip_stft32,
            t_real,
            &d_stft,
            HipGraphScratch::Auto,
            num_frames,
        )
        .unwrap();
    graph
        .encode_convolve(
            &hip_conv32,
            t_real,
            &d_conv,
            HipGraphScratch::Auto,
            num_frames,
        )
        .unwrap();
    assert!(graph.peak_transient_bytes() < graph.unaliased_transient_bytes());
    // SAFETY: Exclusively owned buffers and workspace.
    unsafe { graph.execute_with_workspace(&mut ws).unwrap() };
}

#[test]
fn hip_hardware_wisdom_discrete_vs_uma_crossover_and_repeat_launch() {
    use cauldrun_scheduler::{
        HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom, HostFingerprint, WisdomStr,
    };
    use furrier_hip::hip_crossover_from_wisdom;

    let discrete_fp = HostFingerprint {
        schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
        arch: WisdomStr::from_str_truncating("x86_64"),
        cpu_cores: 32,
        fast_cores: 32,
        l1d_bytes: 49_152,
        l2_bytes: 1_048_576,
        l3_slc_bytes: 67_108_864,
        has_sme2: false,
        has_avx512: true,
        gpu_name: WisdomStr::from_str_truncating("AMD Radeon RX 9070 XT"),
        gpu_is_uma: false,
    };

    let discrete_hw = HardwareWisdom {
        fingerprint: discrete_fp,
        stream_triad_gbps: 110.0,
        l2_bandwidth_gbps: 960.0,
        slc_bandwidth_gbps: 420.0,
        l2_knee_bytes: 1_048_576,
        slc_knee_bytes: 67_108_864,
        scalar_gflops: 56.0,
        simd_peak_gflops: 920.0,
        matrix_peak_gflops: 1_840.0,
        dispatch_overhead_ns: 1_100,
        calibration_elapsed_ms: 95,
        par_min_grain_ns: 4_400,
        det_reduce_leaf_len: 1_024,
        gpu_crossover_flops: 18_000_000,
        gpu_crossover_bytes: 16_777_216,
        sparse_direct_to_supernodal_nnz: 24_576,
        cpu_gpu_split_ratio: 0.25,
        sustained_thermal_concurrency: 16,
    };

    let mut apu_uma_hw = discrete_hw;
    apu_uma_hw.fingerprint.gpu_is_uma = true;
    apu_uma_hw.gpu_crossover_flops = 3_500_000;
    apu_uma_hw.gpu_crossover_bytes = 2_500_000;

    let (disc_f32, disc_f64) = hip_crossover_from_wisdom(&discrete_hw);
    let (uma_f32, uma_f64) = hip_crossover_from_wisdom(&apu_uma_hw);

    assert!(disc_f32 >= 65_536 && disc_f32 > uma_f32);
    assert!(disc_f64 >= 131_072 && disc_f64 > uma_f64);

    let Some(ctx) = require_hip() else {
        return;
    };

    let plan = HipFftPlan::<f32>::new(256).unwrap();
    let flight = ctx.create_flight().unwrap();
    let orig: Vec<[f32; 2]> = deterministic_complex64(4 * 256, 7701)
        .into_iter()
        .map(|z| [z.re as f32, z.im as f32])
        .collect();
    let mut dev = ctx.alloc_device_bytes(orig.len() * 8).unwrap();
    dev.copy_from_host(&orig).unwrap();

    let mut g = HipFftGraph::with_context(ctx);
    plan.encode_device(
        &dev,
        HipGraphScratch::Auto,
        4,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut g,
    )
    .unwrap();
    plan.encode_device(
        &dev,
        HipGraphScratch::Auto,
        4,
        Direction::Inverse,
        Normalization::Normalized,
        &mut g,
    )
    .unwrap();

    let mut ws = HipWorkspace::with_context(ctx).unwrap();
    let prep = g.prepare_with_workspace(&mut ws).unwrap();
    // SAFETY: Buffers and workspace remain live through `launch_repeat_hardware_ns`.
    let hw_ns = unsafe { prep.launch_repeat_hardware_ns(&flight, 4).unwrap() };
    assert!(hw_ns.unwrap_or(0) > 0);
}
