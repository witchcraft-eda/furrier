//! Narrow-band Zoom-FFT via Chirp-Z Transform (`CztPlan`), arbitrary-rank N-dimensional
//! FFT/RFFT (`FftPlanNd` / `RfftPlanNd`), and 3-tone Harmonic Balance (`RealTorusPlanNd`).

use std::f64::consts::TAU;

use furrier::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Zoom-FFT resolving two closely spaced tones (1000.0 Hz and 1004.5 Hz) inside [990, 1015] Hz
    let fs = 8192.0_f64;
    let n = 4096usize;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            (TAU * 1000.0 * t).cos() + 0.5 * (TAU * 1004.5 * t).cos()
        })
        .collect();

    let zoom = CztPlan::<f64>::zoom_fft_hz(n, 251, 990.0, 1015.0, fs, true)?;
    let freqs = zoom_fft_freqs(251, 990.0_f64, 1015.0, true)?;
    let zoomed = zoom.process_real(&signal)?;

    let (peak_idx, peak_val) = zoomed
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.norm().total_cmp(&b.1.norm()))
        .unwrap();
    println!(
        "Zoom-FFT peak at {:.2} Hz (|X| = {:.1})",
        freqs[peak_idx],
        peak_val.norm()
    );

    // 2. Arbitrary-rank 4D real-to-complex FFT round-trip
    let shape = [2usize, 4, 6, 8];
    let rplan = RfftPlanNd::<f64>::new(&shape)?;
    let tensor: Vec<f64> = (0..rplan.input_len())
        .map(|i| ((i as f64) * 0.19).sin() - 0.3 * ((i as f64) * 0.41).cos())
        .collect();

    let spec = rplan.forward(&tensor)?;
    let back = rplan.inverse_normalized(&spec)?;
    let max_err = tensor
        .iter()
        .zip(back.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "4D RFFT {shape:?} -> {:?} round-trip max error: {max_err:.3e}",
        rplan.spectrum_shape()
    );

    // 3. 3-tone multi-frequency Harmonic Balance torus (LO + RF1 + RF2)
    let torus = RealTorusPlanNd::<f64>::new(TorusConfigNd::new(
        vec![1.0e9, 1.05e9, 1.06e9],
        vec![3, 2, 2],
        TorusTruncation::Diamond,
    ))?;
    let mut coeffs = vec![Complex64::new(0.0, 0.0); torus.num_tones()];
    coeffs[0] = Complex64::new(1.0, 0.0); // DC bias
    coeffs[1] = Complex64::new(0.5, -0.25); // fundamental tone

    let grid = torus.ifft_real(&coeffs)?;
    let recovered = torus.fft_real(&grid)?;
    let hb_err = coeffs
        .iter()
        .zip(recovered.iter())
        .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
        .fold(0.0_f64, f64::max);
    println!(
        "3-tone HB torus ({} tones, {:?} grid) max error: {hb_err:.3e}",
        torus.num_tones(),
        torus.grid_shape()
    );

    Ok(())
}
