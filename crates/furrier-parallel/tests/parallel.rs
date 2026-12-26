//! Integration tests for parallel 1D/2D/3D/ND FFT/RFFT, DCT/DST, NUFFT, and spectral drivers.

#[cfg(feature = "spectral")]
use std::f64::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use furrier_core::{
    Complex64, DctNorm, DctPlan, DctType, Direction, DstPlan, DstType, FftPlan, FftPlan2D,
    FftPlan3D, FftWorkspace, MemBuffer, MemStack, Normalization, RfftPlan, RfftPlan2D, RfftPlan3D,
};
use furrier_parallel::{
    CancelToken, Cancelled, DispatchOptions, FftExecutor, ParallelFftError, WorkScheduler,
    par_dct_batch, par_dst_batch, par_fft_1d, par_fft_1d_with, par_fft_2d, par_fft_2d_scratch_req,
    par_fft_2d_with_stack, par_fft_3d, par_fft_batch, par_ifft_1d_normalized,
    par_ifft_1d_normalized_with, par_ifft_2d_normalized, par_ifft_2d_normalized_with_stack,
    par_ifft_3d_normalized, par_ifft_normalized_batch, par_irfft_2d, par_irfft_3d,
    par_irfft_3d_with, par_irfft_batch, par_rfft_2d, par_rfft_3d, par_rfft_3d_with, par_rfft_batch,
};

#[test]
fn parallel_batches_and_2d_match_serial_plans() {
    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();

    // 1D complex batch
    let n = 120;
    let plan = FftPlan::<f64>::new(n).unwrap();
    let batch = 32;
    let orig: Vec<Complex64> = (0..batch * n)
        .map(|i| Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.41).cos()))
        .collect();

    let mut serial = orig.clone();
    for chunk in serial.chunks_exact_mut(n) {
        plan.forward_in_place(chunk).unwrap();
    }

    let mut parallel = orig.clone();
    par_fft_batch(
        sched,
        &plan,
        &mut parallel,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();

    for (a, b) in parallel.iter().zip(serial.iter()) {
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }

    par_ifft_normalized_batch(sched, &plan, &mut parallel, opts.clone()).unwrap();

    for (a, b) in parallel.iter().zip(orig.iter()) {
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }

    // 1D RFFT batch
    let rplan = RfftPlan::<f64>::new(96).unwrap();
    let real: Vec<f64> = (0..batch * 96)
        .map(|i| ((i as f64) * 0.17).sin() + 0.5 * ((i as f64) * 0.71).cos())
        .collect();

    let mut spec = vec![Complex64::new(0.0, 0.0); batch * rplan.spectrum_len()];
    par_rfft_batch(sched, &rplan, &real, &mut spec, opts.clone()).unwrap();

    let mut back = vec![0.0; batch * 96];
    par_irfft_batch(
        sched,
        &rplan,
        &spec,
        &mut back,
        Normalization::Normalized,
        opts.clone(),
    )
    .unwrap();

    for (a, b) in back.iter().zip(real.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // 2D complex & real
    let plan2d = FftPlan2D::<f64>::new(24, 30).unwrap();
    let orig2d: Vec<Complex64> = (0..24 * 30)
        .map(|i| Complex64::new(((i as f64) * 0.31).sin(), ((i as f64) * 0.53).cos()))
        .collect();

    let mut ser2d = orig2d.clone();
    plan2d.forward_in_place(&mut ser2d).unwrap();

    let mut par2d = orig2d.clone();
    par_fft_2d(sched, &plan2d, &mut par2d, Direction::Forward, opts.clone()).unwrap();

    for (a, b) in par2d.iter().zip(ser2d.iter()) {
        assert!((a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11);
    }

    par_ifft_2d_normalized(sched, &plan2d, &mut par2d, opts.clone()).unwrap();

    for (a, b) in par2d.iter().zip(orig2d.iter()) {
        assert!((a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11);
    }

    let rplan2d = RfftPlan2D::<f64>::new(20, 32).unwrap();
    let real2d: Vec<f64> = (0..20 * 32).map(|i| ((i as f64) * 0.19).cos()).collect();
    let ser_r2d = rplan2d.forward(&real2d).unwrap();

    let mut par_r2d = vec![Complex64::new(0.0, 0.0); 20 * 17];
    par_rfft_2d(sched, &rplan2d, &real2d, &mut par_r2d, opts.clone()).unwrap();

    for (a, b) in par_r2d.iter().zip(ser_r2d.iter()) {
        assert!((a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11);
    }

    let mut back_r2d = vec![0.0; 20 * 32];
    par_irfft_2d(
        sched,
        &rplan2d,
        &par_r2d,
        &mut back_r2d,
        Normalization::Normalized,
        opts.clone(),
    )
    .unwrap();

    for (a, b) in back_r2d.iter().zip(real2d.iter()) {
        assert!((a - b).abs() < 1e-11);
    }

    // Large grids (> 4096 elements) exercising parallel cache-padded transpose & with_stack reuse
    for &(rows, cols) in &[(128usize, 128usize), (97, 113), (64, 96)] {
        let plan_lg = FftPlan2D::<f64>::new(rows, cols).unwrap();
        let orig_lg: Vec<Complex64> = (0..rows * cols)
            .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.29).cos()))
            .collect();

        let mut ser_lg = orig_lg.clone();
        plan_lg.forward_in_place(&mut ser_lg).unwrap();

        let mut par_lg = orig_lg.clone();
        let mut mem = MemBuffer::new(par_fft_2d_scratch_req(&plan_lg));
        par_fft_2d_with_stack(
            sched,
            &plan_lg,
            &mut par_lg,
            Direction::Forward,
            MemStack::new(&mut mem),
            opts.clone(),
        )
        .unwrap();

        for (a, b) in par_lg.iter().zip(ser_lg.iter()) {
            assert!(
                (a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10,
                "par_fft_2d_with_stack mismatch for {rows}x{cols}"
            );
        }

        par_ifft_2d_normalized_with_stack(
            sched,
            &plan_lg,
            &mut par_lg,
            MemStack::new(&mut mem),
            opts.clone(),
        )
        .unwrap();

        for (a, b) in par_lg.iter().zip(orig_lg.iter()) {
            assert!(
                (a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11,
                "par_ifft_2d_normalized_with_stack round-trip mismatch for {rows}x{cols}"
            );
        }

        let rplan_lg = RfftPlan2D::<f64>::new(rows, cols).unwrap();
        let real_lg: Vec<f64> = orig_lg.iter().map(|z| z.re).collect();
        let ser_rlg = rplan_lg.forward(&real_lg).unwrap();

        let (_, sc) = rplan_lg.spectrum_shape();
        let mut par_rlg = vec![Complex64::new(0.0, 0.0); rows * sc];
        par_rfft_2d(sched, &rplan_lg, &real_lg, &mut par_rlg, opts.clone()).unwrap();

        for (a, b) in par_rlg.iter().zip(ser_rlg.iter()) {
            assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
        }

        let mut back_rlg = vec![0.0; rows * cols];
        par_irfft_2d(
            sched,
            &rplan_lg,
            &par_rlg,
            &mut back_rlg,
            Normalization::Normalized,
            opts.clone(),
        )
        .unwrap();

        for (a, b) in back_rlg.iter().zip(real_lg.iter()) {
            assert!((a - b).abs() < 1e-11);
        }
    }

    // 3D complex & real parallel transforms (both d0 < 4 and d0 >= 4, > 4096 elements)
    for &(d0, d1, d2) in &[(2usize, 48usize, 64usize), (8, 32, 32)] {
        let p3d = FftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let orig3d: Vec<Complex64> = (0..d0 * d1 * d2)
            .map(|i| Complex64::new(((i as f64) * 0.11).sin(), ((i as f64) * 0.27).cos()))
            .collect();
        let ser3d = p3d.forward(&orig3d).unwrap();

        let mut par3d = orig3d.clone();
        par_fft_3d(sched, &p3d, &mut par3d, Direction::Forward, opts.clone()).unwrap();

        for (a, b) in par3d.iter().zip(ser3d.iter()) {
            assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
        }

        par_ifft_3d_normalized(sched, &p3d, &mut par3d, opts.clone()).unwrap();

        for (a, b) in par3d.iter().zip(orig3d.iter()) {
            assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
        }

        let rp3d = RfftPlan3D::<f64>::new(d0, d1, d2).unwrap();
        let real3d: Vec<f64> = orig3d.iter().map(|z| z.re).collect();
        let ser_r3d = rp3d.forward(&real3d).unwrap();

        let (_, _, sc3) = rp3d.spectrum_shape();
        let mut par_r3d = vec![Complex64::new(0.0, 0.0); d0 * d1 * sc3];
        par_rfft_3d(sched, &rp3d, &real3d, &mut par_r3d, opts.clone()).unwrap();

        for (a, b) in par_r3d.iter().zip(ser_r3d.iter()) {
            assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
        }

        let mut back_r3d = vec![0.0_f64; d0 * d1 * d2];
        par_irfft_3d(
            sched,
            &rp3d,
            &par_r3d,
            &mut back_r3d,
            Normalization::Normalized,
            opts.clone(),
        )
        .unwrap();

        for (a, b) in back_r3d.iter().zip(real3d.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    // Parallel DCT & DST batches + FftExecutor Seq/Parallel parity
    let dct_plan = DctPlan::<f64>::new(64, DctType::Type2, DctNorm::Ortho).unwrap();
    let dst_plan = DstPlan::<f64>::new(64, DstType::Type2, DctNorm::Ortho).unwrap();
    let batch_real: Vec<f64> = (0..64 * 64).map(|i| ((i as f64) * 0.37).sin()).collect();

    let mut dct_par = vec![0.0_f64; batch_real.len()];
    let mut dct_seq = vec![0.0_f64; batch_real.len()];
    par_dct_batch(sched, &dct_plan, &batch_real, &mut dct_par, opts.clone()).unwrap();
    FftExecutor::seq()
        .dct_batch(&dct_plan, &batch_real, &mut dct_seq)
        .unwrap();
    assert_eq!(dct_par, dct_seq);

    let mut dst_par = vec![0.0_f64; batch_real.len()];
    let mut dst_seq = vec![0.0_f64; batch_real.len()];
    par_dst_batch(sched, &dst_plan, &batch_real, &mut dst_par, opts.clone()).unwrap();
    FftExecutor::global_parallel(opts.clone())
        .dst_batch(&dst_plan, &batch_real, &mut dst_seq)
        .unwrap();
    assert_eq!(dst_par, dst_seq);

    // Parallel 3D RFFT/IRFFT with reusable FftWorkspace
    let rp3d_ws = RfftPlan3D::<f64>::new(6, 32, 32).unwrap();
    let real3d_ws: Vec<f64> = (0..6 * 32 * 32)
        .map(|i| ((i as f64) * 0.23).sin())
        .collect();
    let (_, _, sc_ws) = rp3d_ws.spectrum_shape();
    let mut spec3d_ws = vec![Complex64::new(0.0, 0.0); 6 * 32 * sc_ws];
    let mut back3d_ws = vec![0.0_f64; 6 * 32 * 32];
    let mut ws = FftWorkspace::new();

    par_rfft_3d_with(
        sched,
        &rp3d_ws,
        &real3d_ws,
        &mut spec3d_ws,
        &mut ws,
        opts.clone(),
    )
    .unwrap();

    par_irfft_3d_with(
        sched,
        &rp3d_ws,
        &spec3d_ws,
        &mut back3d_ws,
        Normalization::Normalized,
        &mut ws,
        opts.clone(),
    )
    .unwrap();

    for (a, b) in back3d_ws.iter().zip(real3d_ws.iter()) {
        assert!((a - b).abs() < 1e-10);
    }
}

#[test]
fn parallel_1d_four_step_and_bluestein_match_serial() {
    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();
    let mut ws = FftWorkspace::new();

    // Below threshold (serial fast path), square 4-step (65536), non-square smooth 4-step (98304),
    // non-smooth composite 4-step (68000 = 4000 * 17), and prime Bluestein (65537).
    for &n in &[1024usize, 65_536, 98_304, 68_000, 65_537] {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let orig: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.37).cos()))
            .collect();
        let mut ser = orig.clone();
        plan.forward_in_place(&mut ser).unwrap();

        let mut par = orig.clone();
        par_fft_1d_with(
            sched,
            &plan,
            &mut par,
            Direction::Forward,
            &mut ws,
            opts.clone(),
        )
        .unwrap();

        for (a, b) in par.iter().zip(ser.iter()) {
            let err = ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt();
            assert!(err < 1e-9, "par_fft_1d mismatch for N={n}: err={err:e}");
        }

        par_ifft_1d_normalized_with(sched, &plan, &mut par, &mut ws, opts.clone()).unwrap();

        for (a, b) in par.iter().zip(orig.iter()) {
            let err = ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt();
            assert!(
                err < 1e-10,
                "par_ifft_1d round-trip mismatch for N={n}: err={err:e}"
            );
        }

        // Also check convenience allocating entrypoints & FftExecutor parity
        let mut via_exec = orig.clone();
        FftExecutor::global_parallel(opts.clone())
            .fft_1d_with(&plan, &mut via_exec, Direction::Forward, &mut ws)
            .unwrap();

        for (a, b) in via_exec.iter().zip(ser.iter()) {
            let err = ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt();
            assert!(err < 1e-9, "FftExecutor::fft_1d_with mismatch for N={n}");
        }

        FftExecutor::seq()
            .ifft_1d_normalized_with(&plan, &mut via_exec, &mut ws)
            .unwrap();

        for (a, b) in via_exec.iter().zip(orig.iter()) {
            let err = ((a.re - b.re).powi(2) + (a.im - b.im).powi(2)).sqrt();
            assert!(
                err < 1e-10,
                "FftExecutor::Seq ifft_1d_normalized_with mismatch for N={n}"
            );
        }
    }

    // Convenience par_fft_1d / par_ifft_1d_normalized
    let plan = FftPlan::<f64>::new(16_384).unwrap();
    let orig: Vec<Complex64> = (0..16_384)
        .map(|i| Complex64::new(((i as f64) * 0.21).cos(), ((i as f64) * 0.11).sin()))
        .collect();

    let mut buf = orig.clone();
    par_fft_1d(sched, &plan, &mut buf, Direction::Forward, opts.clone()).unwrap();
    par_ifft_1d_normalized(sched, &plan, &mut buf, opts).unwrap();

    for (a, b) in buf.iter().zip(orig.iter()) {
        assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
    }
}

#[test]
fn cancellation_token_aborts_parallel_batch() {
    let sched = WorkScheduler::global();
    let plan = FftPlan::<f64>::new(64).unwrap();
    let mut buf = vec![Complex64::new(1.0, 0.0); 64 * 8];
    let flag = Arc::new(AtomicBool::new(true));
    let opts = DispatchOptions::interactive().with_cancel(CancelToken::flag(flag));

    let res = par_fft_batch(sched, &plan, &mut buf, Direction::Forward, opts.clone());
    assert_eq!(res, Err(ParallelFftError::Cancelled(Cancelled)));

    // Small 2D grid taking serial fast path still honors cancellation
    let plan_sm = FftPlan2D::<f64>::new(16, 16).unwrap();
    let mut buf_sm = vec![Complex64::new(1.0, 0.0); 256];

    let res_sm = par_fft_2d(sched, &plan_sm, &mut buf_sm, Direction::Forward, opts);
    assert_eq!(res_sm, Err(ParallelFftError::Cancelled(Cancelled)));
}

#[cfg(feature = "spectral")]
#[test]
fn parallel_welch_and_stft_match_serial() {
    use furrier_parallel::{par_stft, par_welch};
    use furrier_spectral::{
        Detrend, SpectrumScaling, SpectrumSides, StftOptions, StftPlan, WelchOptions, WelchPlan,
        Window,
    };

    let fs = 8192.0_f64;
    let f0 = 512.0_f64;
    let sig: Vec<f64> = (0..16384)
        .map(|i| {
            let t = (i as f64) / fs;
            1.5 * (TAU * f0 * t).sin() + 0.3 * (TAU * 1300.0 * t).cos()
        })
        .collect();

    for sides in [SpectrumSides::OneSided, SpectrumSides::TwoSided] {
        let w_opts = WelchOptions::new(512)
            .with_overlap(256)
            .with_nfft(1024)
            .with_window(Window::Hann)
            .with_detrend(Detrend::Linear)
            .with_scaling(SpectrumScaling::Density)
            .with_sides(sides);
        let w_plan = WelchPlan::<f64>::new(w_opts).unwrap();

        let serial = w_plan.welch(&sig, fs).unwrap();
        let parallel = par_welch(
            WorkScheduler::global(),
            &w_plan,
            &sig,
            fs,
            DispatchOptions::interactive(),
        )
        .unwrap();

        assert_eq!(parallel.segments, serial.segments);
        assert_eq!(parallel.nfft, serial.nfft);
        assert_eq!(parallel.scaling, serial.scaling);
        assert_eq!(parallel.sides, serial.sides);
        assert_eq!(parallel.freqs, serial.freqs);

        for (a, b) in parallel.values.iter().zip(serial.values.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "a={a} b={b}");
        }
    }

    let stft_plan = StftPlan::<f64>::new(StftOptions::new(256, 64)).unwrap();

    let ser_stft = stft_plan.stft(&sig, fs).unwrap();
    let par_stft_rep = par_stft(
        WorkScheduler::global(),
        &stft_plan,
        &sig,
        fs,
        DispatchOptions::interactive(),
    )
    .unwrap();

    assert_eq!(par_stft_rep.num_frames, ser_stft.num_frames);
    assert_eq!(par_stft_rep.freq_bins, ser_stft.freq_bins);
    assert_eq!(par_stft_rep.times, ser_stft.times);
    assert_eq!(par_stft_rep.freqs, ser_stft.freqs);

    for (a, b) in par_stft_rep.frames.iter().zip(ser_stft.frames.iter()) {
        assert!((a.re - b.re).abs() < 1e-12 && (a.im - b.im).abs() < 1e-12);
    }

    // Parallel CSD, coherence, and transfer function match serial WelchPlan
    let sig_y: Vec<f64> = (0..16384)
        .map(|i| {
            let t = (i as f64) / fs;
            0.75 * (TAU * f0 * t - 0.5).sin() + 0.1 * (TAU * 900.0 * t).cos()
        })
        .collect();

    let w_opts = WelchOptions::new(512)
        .with_overlap(256)
        .with_nfft(1024)
        .with_window(Window::Hann)
        .with_detrend(Detrend::Linear)
        .with_sides(SpectrumSides::OneSided);
    let w_plan = WelchPlan::<f64>::new(w_opts).unwrap();
    let par_exec = FftExecutor::global_parallel(DispatchOptions::interactive());

    let ser_csd = w_plan.csd(&sig, &sig_y, fs).unwrap();
    let par_csd_rep = par_exec.csd(&w_plan, &sig, &sig_y, fs).unwrap();
    assert_eq!(par_csd_rep.segments, ser_csd.segments);
    for (a, b) in par_csd_rep.values.iter().zip(ser_csd.values.iter()) {
        assert!((a.re - b.re).abs() <= 1e-12 * b.re.abs().max(1.0));
        assert!((a.im - b.im).abs() <= 1e-12 * b.im.abs().max(1.0));
    }

    let ser_coh = w_plan.coherence(&sig, &sig_y, fs).unwrap();
    let par_coh_rep = par_exec.coherence(&w_plan, &sig, &sig_y, fs).unwrap();
    for (a, b) in par_coh_rep.values.iter().zip(ser_coh.values.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    let ser_tf = w_plan.tfestimate(&sig, &sig_y, fs).unwrap();
    let par_tf_rep = par_exec.tfestimate(&w_plan, &sig, &sig_y, fs).unwrap();
    for (a, b) in par_tf_rep.response.iter().zip(ser_tf.response.iter()) {
        assert!((a.re - b.re).abs() <= 1e-11 * b.re.abs().max(1.0));
        assert!((a.im - b.im).abs() <= 1e-11 * b.im.abs().max(1.0));
    }
}

#[test]
fn parallel_2d_dct_dst_and_nd_transforms_match_serial() {
    use furrier_core::{DctPlan2D, DstPlan2D, FftPlanNd, RfftPlanNd};
    use furrier_parallel::{par_dct_2d, par_dst_2d, par_fft_nd, par_rfft_nd};

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();
    let par_exec = FftExecutor::parallel(sched, opts.clone());
    let mut ws = FftWorkspace::new();

    // 2D DCT & DST above parallel threshold (> 4096 elements)
    let (rows, cols) = (72usize, 80usize);
    let real_grid: Vec<f64> = (0..rows * cols)
        .map(|i| ((i as f64) * 0.13).sin() - 0.3 * ((i as f64) * 0.29).cos())
        .collect();

    let dct2d = DctPlan2D::<f64>::new(rows, cols, DctType::Type2, DctNorm::Ortho).unwrap();
    let ser_dct = dct2d.process(&real_grid).unwrap();
    let mut par_dct = vec![0.0_f64; rows * cols];
    par_dct_2d(sched, &dct2d, &real_grid, &mut par_dct, opts.clone()).unwrap();
    for (a, b) in par_dct.iter().zip(ser_dct.iter()) {
        assert!((a - b).abs() < 1e-11);
    }

    let mut in_place_dct = real_grid.clone();
    par_exec
        .dct_2d_in_place_with(&dct2d, &mut in_place_dct, &mut ws)
        .unwrap();
    for (a, b) in in_place_dct.iter().zip(ser_dct.iter()) {
        assert!((a - b).abs() < 1e-11);
    }

    let dst2d = DstPlan2D::<f64>::new(rows, cols, DstType::Type3, DctNorm::Ortho).unwrap();
    let ser_dst = dst2d.process(&real_grid).unwrap();
    let mut par_dst = vec![0.0_f64; rows * cols];
    par_dst_2d(sched, &dst2d, &real_grid, &mut par_dst, opts.clone()).unwrap();
    for (a, b) in par_dst.iter().zip(ser_dst.iter()) {
        assert!((a - b).abs() < 1e-11);
    }

    // 4D complex & real ND FFT above parallel threshold (4 * 8 * 16 * 16 = 8192)
    let shape = [4usize, 8, 16, 16];
    let n_total: usize = shape.iter().product();
    let nd_in: Vec<Complex64> = (0..n_total)
        .map(|i| Complex64::new(((i as f64) * 0.09).sin(), ((i as f64) * 0.17).cos()))
        .collect();

    let nd_plan = FftPlanNd::<f64>::new(&shape).unwrap();
    let ser_nd = nd_plan.forward(&nd_in).unwrap();

    let mut par_nd = nd_in.clone();
    par_fft_nd(
        sched,
        &nd_plan,
        &mut par_nd,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    for (a, b) in par_nd.iter().zip(ser_nd.iter()) {
        assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
    }

    par_exec
        .ifft_nd_normalized_with(&nd_plan, &mut par_nd, &mut ws)
        .unwrap();
    for (a, b) in par_nd.iter().zip(nd_in.iter()) {
        assert!((a.re - b.re).abs() < 1e-11 && (a.im - b.im).abs() < 1e-11);
    }

    // Axis-selective ND parallel FFT (axes [0, 2] only)
    let sel_plan = FftPlanNd::<f64>::new_axes(&shape, &[0, 2]).unwrap();
    let ser_sel = sel_plan.forward(&nd_in).unwrap();
    let mut par_sel = nd_in.clone();
    par_exec
        .fft_nd_with(&sel_plan, &mut par_sel, Direction::Forward, &mut ws)
        .unwrap();
    for (a, b) in par_sel.iter().zip(ser_sel.iter()) {
        assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
    }

    // 4D real RFFT / IRFFT
    let rnd_plan = RfftPlanNd::<f64>::new(&shape).unwrap();
    let real_nd: Vec<f64> = nd_in.iter().map(|z| z.re).collect();
    let ser_rnd = rnd_plan.forward(&real_nd).unwrap();

    let mut par_rnd = vec![Complex64::new(0.0, 0.0); rnd_plan.spectrum_len()];
    par_rfft_nd(sched, &rnd_plan, &real_nd, &mut par_rnd, opts).unwrap();
    for (a, b) in par_rnd.iter().zip(ser_rnd.iter()) {
        assert!((a.re - b.re).abs() < 1e-10 && (a.im - b.im).abs() < 1e-10);
    }

    let mut back_rnd = vec![0.0_f64; n_total];
    par_exec
        .irfft_nd_with(
            &rnd_plan,
            &par_rnd,
            &mut back_rnd,
            Normalization::Normalized,
            &mut ws,
        )
        .unwrap();
    for (a, b) in back_rnd.iter().zip(real_nd.iter()) {
        assert!((a - b).abs() < 1e-11);
    }
}

#[cfg(feature = "spectral")]
#[test]
fn parallel_batched_torus_and_nd_torus_match_serial() {
    use furrier_parallel::{
        par_torus_fft_batch, par_torus_ifft_batch, par_torus_nd_fft_batch, par_torus_nd_ifft_batch,
    };
    use furrier_spectral::{
        RealTorusPlan, RealTorusPlanNd, TorusConfig, TorusConfigNd, TorusTruncation,
    };

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();
    let par_exec = FftExecutor::parallel(sched, opts.clone());
    let seq_exec = FftExecutor::seq();

    // 2-tone batch above parallel threshold
    let torus = RealTorusPlan::<f64>::new(
        TorusConfig::two_tone(1.0e9, 4, 1.001e9, 3, TorusTruncation::Diamond).with_oversample(2),
    )
    .unwrap();
    let batch = 16usize;
    let nt = torus.num_tones();
    let ns = torus.num_samples();

    let mut specs = vec![Complex64::new(0.0, 0.0); batch * nt];
    for b in 0..batch {
        specs[b * nt] = Complex64::new(0.5 + 0.1 * (b as f64), 0.0);
        for t in 1..nt {
            let phase = (b * nt + t) as f64;
            specs[b * nt + t] = Complex64::new(
                0.2 * (phase * 0.31).cos() / (t as f64),
                -0.15 * (phase * 0.53).sin() / (t as f64),
            );
        }
    }

    let mut par_samples = vec![0.0_f64; batch * ns];
    let mut seq_samples = vec![0.0_f64; batch * ns];
    par_torus_ifft_batch(sched, &torus, &specs, &mut par_samples, opts.clone()).unwrap();
    seq_exec
        .torus_ifft_batch(&torus, &specs, &mut seq_samples)
        .unwrap();

    for (a, b) in par_samples.iter().zip(seq_samples.iter()) {
        assert!((a - b).abs() < 1e-13);
    }

    let mut par_back = vec![Complex64::new(0.0, 0.0); batch * nt];
    par_torus_fft_batch(sched, &torus, &par_samples, &mut par_back, opts.clone()).unwrap();

    for (a, b) in par_back.iter().zip(specs.iter()) {
        assert!((a.re - b.re).abs() < 1e-13 && (a.im - b.im).abs() < 1e-13);
    }

    // 3-tone RealTorusPlanNd batch via free functions and FftExecutor
    let cfg_nd = TorusConfigNd::new(
        vec![1.0e9, 1.01e9, 1.013e9],
        vec![2, 2, 2],
        TorusTruncation::Diamond,
    )
    .with_oversample(2);
    let torus_nd = RealTorusPlanNd::<f64>::new(cfg_nd).unwrap();
    let nt_nd = torus_nd.num_tones();
    let ns_nd = torus_nd.num_samples();
    let batch_nd = 8usize;

    let mut specs_nd = vec![Complex64::new(0.0, 0.0); batch_nd * nt_nd];
    for b in 0..batch_nd {
        specs_nd[b * nt_nd] = Complex64::new(1.0 + 0.05 * (b as f64), 0.0);
        for t in 1..nt_nd {
            let phase = (b * nt_nd + t) as f64;
            specs_nd[b * nt_nd + t] = Complex64::new(
                0.1 * (phase * 0.41).sin() / (t as f64),
                0.08 * (phase * 0.73).cos() / (t as f64),
            );
        }
    }

    let mut par_samp_nd = vec![0.0_f64; batch_nd * ns_nd];
    let mut exec_samp_nd = vec![0.0_f64; batch_nd * ns_nd];
    par_torus_nd_ifft_batch(sched, &torus_nd, &specs_nd, &mut par_samp_nd, opts.clone()).unwrap();
    par_exec
        .torus_nd_ifft_batch(&torus_nd, &specs_nd, &mut exec_samp_nd)
        .unwrap();
    assert_eq!(par_samp_nd, exec_samp_nd);

    let mut back_nd = vec![Complex64::new(0.0, 0.0); batch_nd * nt_nd];
    let mut seq_back_nd = vec![Complex64::new(0.0, 0.0); batch_nd * nt_nd];
    par_torus_nd_fft_batch(sched, &torus_nd, &par_samp_nd, &mut back_nd, opts).unwrap();
    seq_exec
        .torus_nd_fft_batch(&torus_nd, &par_samp_nd, &mut seq_back_nd)
        .unwrap();

    for ((a, b), c) in back_nd.iter().zip(seq_back_nd.iter()).zip(specs_nd.iter()) {
        assert!((a.re - b.re).abs() < 1e-13 && (a.im - b.im).abs() < 1e-13);
        assert!((a.re - c.re).abs() < 1e-13 && (a.im - c.im).abs() < 1e-13);
    }
}

#[test]
fn parallel_nufft_1d_2d_3d_and_czt_batch_match_serial() {
    use furrier_core::{CztPlan, NufftOptions, NufftPlan1D, NufftPlan2D, NufftPlan3D};
    use furrier_parallel::{
        par_czt_batch, par_czt_real_batch, par_nufft_1d_type1, par_nufft_1d_type2,
        par_nufft_2d_type1, par_nufft_2d_type2, par_nufft_3d_type1, par_nufft_3d_type2,
    };

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();
    let par_exec = FftExecutor::parallel(sched, opts.clone());
    let seq_exec = FftExecutor::seq();

    let make_coords = |m: usize, seed: f64| -> Vec<f64> {
        (0..m)
            .map(|j| {
                let u = (((j as f64) + 1.0) * 0.618_033_988_749_894_9 + seed).fract();
                (u - 0.5) * 4.0 * std::f64::consts::PI
            })
            .collect()
    };
    let make_complex = |m: usize, seed: f64| -> Vec<Complex64> {
        (0..m)
            .map(|j| {
                let t = (j as f64) + 1.0 + seed;
                Complex64::new((t * 0.71).sin(), (t * 0.53).cos())
            })
            .collect()
    };
    let rel_err = |a: &[Complex64], b: &[Complex64]| -> f64 {
        let num = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x.re - y.re).powi(2) + (x.im - y.im).powi(2))
            .sum::<f64>()
            .sqrt();
        let den = b
            .iter()
            .map(|y| y.re * y.re + y.im * y.im)
            .sum::<f64>()
            .sqrt()
            .max(1e-30);
        num / den
    };

    // 1. Parallel 1D NUFFT (M = 4096, N = 256 -> nf >= 512 >= 4 * w, exercises two-color stripes!)
    let m1 = 4096usize;
    let x1 = make_coords(m1, 0.13);
    let c1 = make_complex(m1, 0.21);
    let p1 = NufftPlan1D::<f64>::new(256, NufftOptions::new(1e-12)).unwrap();

    let ser_1t1 = p1.type1(&x1, &c1, Direction::Forward).unwrap();
    let mut par_1t1 = vec![Complex64::new(0.0, 0.0); p1.num_modes()];
    par_nufft_1d_type1(
        sched,
        &p1,
        &x1,
        &c1,
        &mut par_1t1,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_err(&par_1t1, &ser_1t1) < 1e-13);

    let ser_1t2 = p1.type2(&x1, &ser_1t1, Direction::Inverse).unwrap();
    let mut par_1t2 = vec![Complex64::new(0.0, 0.0); m1];
    par_nufft_1d_type2(
        sched,
        &p1,
        &x1,
        &ser_1t1,
        &mut par_1t2,
        Direction::Inverse,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_err(&par_1t2, &ser_1t2) < 1e-13);

    // 2. Parallel 2D NUFFT (M = 2048, 36x32 -> nf0 >= 72 >= 4 * w, exercises two-color stripes!)
    let m2 = 2048usize;
    let x2 = make_coords(m2, 0.31);
    let y2 = make_coords(m2, 0.67);
    let c2 = make_complex(m2, 0.43);
    let p2 = NufftPlan2D::<f64>::new(36, 32, NufftOptions::new(1e-9)).unwrap();

    let ser_2t1 = p2.type1(&x2, &y2, &c2, Direction::Forward).unwrap();
    let mut par_2t1 = vec![Complex64::new(0.0, 0.0); p2.num_modes()];
    par_nufft_2d_type1(
        sched,
        &p2,
        &x2,
        &y2,
        &c2,
        &mut par_2t1,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_err(&par_2t1, &ser_2t1) < 1e-13);

    let ser_2t2 = p2.type2(&x2, &y2, &ser_2t1, Direction::Inverse).unwrap();
    let mut par_2t2 = vec![Complex64::new(0.0, 0.0); m2];
    par_nufft_2d_type2(
        sched,
        &p2,
        &x2,
        &y2,
        &ser_2t1,
        &mut par_2t2,
        Direction::Inverse,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_err(&par_2t2, &ser_2t2) < 1e-13);

    // 3. Parallel 3D NUFFT (M = 1024, 16x10x10 -> nf0 >= 36 >= 4 * w for tol=1e-6!)
    let m3 = 1024usize;
    let x3 = make_coords(m3, 0.19);
    let y3 = make_coords(m3, 0.47);
    let z3 = make_coords(m3, 0.83);
    let c3 = make_complex(m3, 0.91);
    let p3 = NufftPlan3D::<f64>::new(16, 10, 10, NufftOptions::new(1e-6)).unwrap();

    let ser_3t1 = p3.type1(&x3, &y3, &z3, &c3, Direction::Forward).unwrap();
    let mut par_3t1 = vec![Complex64::new(0.0, 0.0); p3.num_modes()];
    par_nufft_3d_type1(
        sched,
        &p3,
        &x3,
        &y3,
        &z3,
        &c3,
        &mut par_3t1,
        Direction::Forward,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_err(&par_3t1, &ser_3t1) < 1e-13);

    let ser_3t2 = p3
        .type2(&x3, &y3, &z3, &ser_3t1, Direction::Inverse)
        .unwrap();
    let mut par_3t2 = vec![Complex64::new(0.0, 0.0); m3];
    par_nufft_3d_type2(
        sched,
        &p3,
        &x3,
        &y3,
        &z3,
        &ser_3t1,
        &mut par_3t2,
        Direction::Inverse,
        opts.clone(),
    )
    .unwrap();
    assert!(rel_err(&par_3t2, &ser_3t2) < 1e-13);

    // Verify FftExecutor NUFFT methods (Seq vs Parallel)
    let mut ws = FftWorkspace::new();
    let mut exec_t1 = vec![Complex64::new(0.0, 0.0); p2.num_modes()];
    let mut exec_t2 = vec![Complex64::new(0.0, 0.0); m2];
    par_exec
        .nufft_2d_type1_with(
            &p2,
            &x2,
            &y2,
            &c2,
            &mut exec_t1,
            Direction::Forward,
            &mut ws,
        )
        .unwrap();
    seq_exec
        .nufft_2d_type2_with(
            &p2,
            &x2,
            &y2,
            &exec_t1,
            &mut exec_t2,
            Direction::Inverse,
            &mut ws,
        )
        .unwrap();
    assert!(rel_err(&exec_t1, &ser_2t1) < 1e-13);
    assert!(rel_err(&exec_t2, &ser_2t2) < 1e-13);

    // 4. Parallel CZT batch (complex & real)
    let czt_plan = CztPlan::<f64>::zoom_fft_hz(128, 64, 50.0, 200.0, 1024.0, true).unwrap();
    let batch = 32usize;
    let czt_in = make_complex(batch * 128, 1.5);
    let czt_real_in: Vec<f64> = czt_in.iter().map(|z| z.re).collect();

    let mut czt_par = vec![Complex64::new(0.0, 0.0); batch * 64];
    let mut czt_seq = vec![Complex64::new(0.0, 0.0); batch * 64];
    par_czt_batch(sched, &czt_plan, &czt_in, &mut czt_par, opts.clone()).unwrap();
    seq_exec
        .czt_batch(&czt_plan, &czt_in, &mut czt_seq)
        .unwrap();
    assert!(rel_err(&czt_par, &czt_seq) < 1e-13);

    let mut czt_r_par = vec![Complex64::new(0.0, 0.0); batch * 64];
    let mut czt_r_exec = vec![Complex64::new(0.0, 0.0); batch * 64];
    par_czt_real_batch(sched, &czt_plan, &czt_real_in, &mut czt_r_par, opts.clone()).unwrap();
    par_exec
        .czt_real_batch(&czt_plan, &czt_real_in, &mut czt_r_exec)
        .unwrap();
    assert_eq!(czt_r_par, czt_r_exec);

    // Verify cancellation honored on NUFFT and CZT batch
    let cancel_opts = DispatchOptions::interactive()
        .with_cancel(CancelToken::flag(Arc::new(AtomicBool::new(true))));
    assert_eq!(
        par_nufft_1d_type1(
            sched,
            &p1,
            &x1,
            &c1,
            &mut par_1t1,
            Direction::Forward,
            cancel_opts.clone()
        ),
        Err(ParallelFftError::Cancelled(Cancelled))
    );
    assert_eq!(
        par_czt_batch(sched, &czt_plan, &czt_in, &mut czt_par, cancel_opts),
        Err(ParallelFftError::Cancelled(Cancelled))
    );
}

#[cfg(feature = "spectral")]
#[test]
fn parallel_convolve_fft_2d_matches_serial_across_modes() {
    use furrier_parallel::par_convolve_fft_2d;
    use furrier_spectral::{ConvolveMode, convolve_fft_2d};

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();
    let par_exec = FftExecutor::parallel(sched, opts.clone());
    let seq_exec = FftExecutor::seq();

    let a_shape = (64usize, 72usize);
    let b_shape = (17usize, 19usize);
    let a: Vec<f64> = (0..a_shape.0 * a_shape.1)
        .map(|i| ((i as f64) * 0.23).sin() + 0.4 * ((i as f64) * 0.61).cos())
        .collect();
    let b: Vec<f64> = (0..b_shape.0 * b_shape.1)
        .map(|i| ((i as f64) * 0.37).cos() * 0.25)
        .collect();

    for mode in [ConvolveMode::Full, ConvolveMode::Same, ConvolveMode::Valid] {
        let (ser, ser_shape) = convolve_fft_2d(&a, a_shape, &b, b_shape, mode).unwrap();
        let (par, par_shape) =
            par_convolve_fft_2d(sched, &a, a_shape, &b, b_shape, mode, opts.clone()).unwrap();
        let (ex_par, ex_shape) = par_exec
            .convolve_fft_2d(&a, a_shape, &b, b_shape, mode)
            .unwrap();
        let (ex_seq, _) = seq_exec
            .convolve_fft_2d(&a, a_shape, &b, b_shape, mode)
            .unwrap();

        assert_eq!(par_shape, ser_shape);
        assert_eq!(ex_shape, ser_shape);
        assert_eq!(ex_seq, ser);

        let max_err = par
            .iter()
            .zip(ser.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        let max_ref = ser.iter().map(|y| y.abs()).fold(1.0_f64, f64::max);
        assert!(
            max_err / max_ref < 1e-13,
            "par_convolve_fft_2d {mode:?}: rel_err={:e}",
            max_err / max_ref
        );

        let max_ex = ex_par
            .iter()
            .zip(ser.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_ex / max_ref < 1e-13);
    }

    let cancel_opts = DispatchOptions::interactive()
        .with_cancel(CancelToken::flag(Arc::new(AtomicBool::new(true))));
    assert_eq!(
        par_convolve_fft_2d(
            sched,
            &a,
            a_shape,
            &b,
            b_shape,
            ConvolveMode::Full,
            cancel_opts
        ),
        Err(ParallelFftError::Cancelled(Cancelled))
    );
}

#[cfg(feature = "spectral")]
#[test]
fn parallel_out_of_core_welch_matches_monolithic_within_1e_13() {
    use furrier_parallel::par_out_of_core_welch;
    use furrier_spectral::{SliceChunkSource, WelchOptions, WelchPlan, Window};

    let sched = WorkScheduler::global();
    let fs = 8_192.0_f64;
    let n = 40_000usize;
    let sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            (std::f64::consts::TAU * 320.0 * t).sin()
                + 0.4 * (std::f64::consts::TAU * 1280.0 * t).cos()
        })
        .collect();

    let w_opts = WelchOptions::new(512)
        .with_overlap(256)
        .with_window(Window::Hann);
    let plan = WelchPlan::<f64>::new(w_opts).unwrap();
    let ref_psd = plan.welch(&sig, fs).unwrap();

    for macro_chunk_len in [4096usize, 20_480usize] {
        let mut src = SliceChunkSource::new(&sig);
        let par_psd = par_out_of_core_welch(
            sched,
            &plan,
            &mut src,
            fs,
            macro_chunk_len,
            DispatchOptions::interactive(),
        )
        .unwrap();

        assert_eq!(par_psd.segments, ref_psd.segments);
        for (&a, &b) in par_psd.values.iter().zip(ref_psd.values.iter()) {
            assert!(
                (a - b).abs() / b.abs().max(1e-30) < 1e-13,
                "par_out_of_core_welch (chunk={macro_chunk_len}) mismatch: {a} vs {b}"
            );
        }
    }
}

#[test]
fn par_rfft_2d_single_column_and_batch_with_workspace() {
    use furrier_core::{FftWorkspace, Normalization, RfftPlan2D};
    use furrier_parallel::{par_fft_batch_with, par_irfft_2d_with, par_rfft_2d_with};

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();
    let mut ws = FftWorkspace::new();

    // Large degenerate single-column 2D RFFT takes the serial no-transpose fast path.
    let plan2d = RfftPlan2D::<f64>::new(20_000, 1).unwrap();
    let input: Vec<f64> = (0..20_000).map(|i| ((i as f64) * 0.03).sin()).collect();
    let mut spec = vec![Complex64::new(0.0, 0.0); 20_000];
    let mut back = vec![0.0_f64; 20_000];

    par_rfft_2d_with(sched, &plan2d, &input, &mut spec, &mut ws, opts.clone()).unwrap();
    par_irfft_2d_with(
        sched,
        &plan2d,
        &spec,
        &mut back,
        Normalization::Normalized,
        &mut ws,
        opts.clone(),
    )
    .unwrap();

    for (&a, &b) in back.iter().zip(input.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    // Small batch reusing workspace exercises the zero-alloc serial fast path.
    let plan1d = FftPlan::<f64>::new(64).unwrap();
    let mut buf: Vec<Complex64> = (0..64 * 4)
        .map(|i| Complex64::new(((i as f64) * 0.7).sin(), ((i as f64) * 0.3).cos()))
        .collect();
    let orig = buf.clone();

    par_fft_batch_with(
        sched,
        &plan1d,
        &mut buf,
        Direction::Forward,
        &mut ws,
        opts.clone(),
    )
    .unwrap();
    par_fft_batch_with(sched, &plan1d, &mut buf, Direction::Inverse, &mut ws, opts).unwrap();

    for (a, b) in buf.iter().zip(orig.iter()) {
        assert!((a.re / 64.0 - b.re).abs() < 1e-12);
        assert!((a.im / 64.0 - b.im).abs() < 1e-12);
    }
}
