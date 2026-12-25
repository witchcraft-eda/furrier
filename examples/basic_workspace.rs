//! Zero-allocation 1D, 2D, and real-to-complex FFTs reusing a single [`FftWorkspace`].

use std::f64::consts::TAU;

use furrier::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut ws = FftWorkspace::new();

    // 1. 1D complex FFT round-trip (reusing `ws` across calls with zero heap allocations)
    let plan1d = FftPlan::<f64>::new(1024)?;
    let mut buf: Vec<Complex64> = (0..1024)
        .map(|i| {
            let t = (i as f64) / 1024.0;
            Complex64::new((TAU * 13.0 * t).cos(), (TAU * 13.0 * t).sin())
        })
        .collect();
    let orig = buf.clone();

    plan1d.forward_with(&mut buf, &mut ws)?;
    assert!((buf[13].re - 1024.0).abs() < 1e-10);

    plan1d.inverse_normalized_with(&mut buf, &mut ws)?;
    let max_err = buf
        .iter()
        .zip(orig.iter())
        .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
        .fold(0.0_f64, f64::max);
    println!("1D FFT(1024) round-trip max error: {max_err:.3e}");

    // 2. Real-to-complex 1D RFFT + normalized IRFFT
    let rplan = RfftPlan::<f64>::new(512)?;
    let real_in: Vec<f64> = (0..512)
        .map(|i| (TAU * 9.0 * (i as f64) / 512.0).sin())
        .collect();
    let mut spec = vec![Complex64::new(0.0, 0.0); rplan.spectrum_len()];
    let mut real_out = vec![0.0_f64; 512];

    rplan.forward_with(&real_in, &mut spec, &mut ws)?;
    rplan.inverse_normalized_with(&spec, &mut real_out, &mut ws)?;
    let r_err = real_in
        .iter()
        .zip(real_out.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("1D RFFT(512) round-trip max error: {r_err:.3e}");

    // 3. 2D complex FFT sharing the same workspace
    let plan2d = FftPlan2D::<f64>::new(32, 64)?;
    let mut grid: Vec<Complex64> = (0..32 * 64)
        .map(|i| Complex64::new(((i as f64) * 0.13).sin(), ((i as f64) * 0.29).cos()))
        .collect();
    let orig_grid = grid.clone();

    plan2d.forward_with(&mut grid, &mut ws)?;
    plan2d.inverse_normalized_with(&mut grid, &mut ws)?;

    let err_2d = grid
        .iter()
        .zip(orig_grid.iter())
        .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
        .fold(0.0_f64, f64::max);
    println!(
        "2D FFT(32x64) round-trip max error: {err_2d:.3e} (workspace peak {} bytes)",
        ws.capacity_bytes()
    );

    Ok(())
}
