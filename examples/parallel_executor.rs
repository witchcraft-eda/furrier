//! Unified sequential-or-parallel execution with [`FftExecutor`] across 2D, ND, and Welch/coherence.

use std::f64::consts::TAU;

use furrier::prelude::*;

fn run_pipeline(exec: &FftExecutor<'_>) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let mut ws = FftWorkspace::new();

    // 2D complex FFT round-trip
    let plan2d = FftPlan2D::<f64>::new(128, 128)?;
    let mut grid: Vec<Complex64> = (0..128 * 128)
        .map(|i| Complex64::new(((i as f64) * 0.11).sin(), ((i as f64) * 0.23).cos()))
        .collect();
    let orig = grid.clone();

    exec.fft_2d_with(&plan2d, &mut grid, Direction::Forward, &mut ws)?;
    exec.ifft_2d_normalized_with(&plan2d, &mut grid, &mut ws)?;

    let err_2d = grid
        .iter()
        .zip(orig.iter())
        .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
        .fold(0.0_f64, f64::max);

    // Welch coherence between two correlated signals
    let fs = 8192.0_f64;
    let x: Vec<f64> = (0..8192)
        .map(|i| (TAU * 512.0 * (i as f64) / fs).sin())
        .collect();
    let y: Vec<f64> = (0..8192)
        .map(|i| 0.7 * (TAU * 512.0 * (i as f64) / fs - 0.4).sin())
        .collect();

    let w_plan = WelchPlan::<f64>::new(WelchOptions::new(512).with_overlap(256))?;
    let coh = exec.coherence(&w_plan, &x, &y, fs)?;
    let peak_coh = coh.values[32];

    Ok((err_2d, peak_coh))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let seq = FftExecutor::seq();
    let par = FftExecutor::global_parallel(DispatchOptions::interactive());

    let (seq_err, seq_coh) = run_pipeline(&seq)?;
    let (par_err, par_coh) = run_pipeline(&par)?;

    println!("Sequential: 2D err = {seq_err:.3e}, coherence(512 Hz) = {seq_coh:.6}");
    println!("Parallel:   2D err = {par_err:.3e}, coherence(512 Hz) = {par_coh:.6}");

    Ok(())
}
