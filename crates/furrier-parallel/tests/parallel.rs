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

    // Below threshold (serial fast path), square 4-step (16384), non-square smooth 4-step (24576),
    // non-smooth composite 4-step (17000 = 1000 * 17), and prime Bluestein (16411).
    for &n in &[1024usize, 16_384, 24_576, 17_000, 16_411] {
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
}
