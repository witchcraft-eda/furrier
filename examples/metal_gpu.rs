//! Apple Silicon Metal GPU FP32 and ~48-bit double-single 1D/3D FFT, DCT-II, and batched
//! linear convolution (`MetalConvolver`), reusing a single [`MetalWorkspace`].

use furrier::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if MetalContext::global().is_none() {
        println!("Metal GPU is unavailable on this host; skipping GPU example.");
        return Ok(());
    }

    let mut ws = MetalWorkspace::new()?;

    // 1. 1D ~48-bit double-single GPU FFT compared against CPU f64
    let n = 1024usize;
    let cpu = FftPlan::<f64>::new(n)?;
    let gpu = MetalFftPlan::<f64>::new(n)?;

    let input: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new(((i as f64) * 0.37).sin(), ((i as f64) * 0.71).cos()))
        .collect();
    let cpu_out = cpu.forward(&input)?;
    let mut gpu_out = input.clone();
    gpu.forward_in_place_with(&mut gpu_out, &mut ws)?;

    let rel_err = gpu_out
        .iter()
        .zip(cpu_out.iter())
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f64, f64::max)
        / cpu_out
            .iter()
            .map(|z| z.re.hypot(z.im))
            .fold(1.0_f64, f64::max);
    println!("Metal DS 1D FFT(1024) max rel error vs CPU f64: {rel_err:.3e}");

    // 2. 3D FP32 GPU FFT round-trip
    let gpu3 = MetalFftPlan3D::<f32>::new(8, 8, 16)?;
    let vol: Vec<Complex32> = (0..8 * 8 * 16)
        .map(|i| Complex32::new(((i as f32) * 0.13).sin(), ((i as f32) * 0.29).cos()))
        .collect();
    let spec3 = gpu3.forward(&vol)?;
    let back3 = gpu3.inverse_normalized(&spec3)?;
    let err3 = vol
        .iter()
        .zip(back3.iter())
        .map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs()))
        .fold(0.0_f32, f32::max);
    println!("Metal FP32 3D FFT(8x8x16) round-trip max error: {err3:.3e}");

    // 3. GPU orthonormal DCT-II + batched GPU convolution
    let dct = MetalDctPlan::<f64>::new(64, DctType::Type2, DctNorm::Ortho)?;
    let real_sig: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.2).cos()).collect();
    let dct_out = dct.process(&real_sig)?;
    println!("Metal DS DCT-II(64) DC bin = {:.4}", dct_out[0]);

    let conv = MetalConvolver::<f64>::new(64, &[0.5, 0.25, 0.125])?;
    let y = conv.convolve(&real_sig)?;
    println!(
        "Metal DS Convolver output len = {}, y[0] = {:.4} (workspace {} bytes)",
        y.len(),
        y[0],
        ws.capacity_bytes()
    );

    Ok(())
}
