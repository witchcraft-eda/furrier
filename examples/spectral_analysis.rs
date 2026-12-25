//! Spectral analysis tour: Welch & DPSS multitaper PSD, Lomb–Scargle on non-uniform samples,
//! IEEE-1241 tone metrics, SSB phase-noise RMS jitter, and streaming UPOLS partitioned convolution.

use std::f64::consts::TAU;

use furrier::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fs = 8192.0_f64;
    let n = 4096usize;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            1.0 * (TAU * 512.0 * t).sin() + 0.01 * (TAU * 1536.0 * t).sin()
        })
        .collect();

    // 1. Welch PSD & Thomson adaptive DPSS multitaper PSD
    let w_rep = welch(
        &signal,
        fs,
        WelchOptions::new(512)
            .with_overlap(256)
            .with_window(Window::Hann),
    )?;
    let mt_rep = multitaper_psd(&signal, fs, MultitaperOptions::new(3.5))?;
    println!(
        "Welch total band power: {:.4}, Multitaper total band power: {:.4}",
        w_rep.band_power(0.0, fs / 2.0)?,
        mt_rep.band_power(0.0, fs / 2.0)?
    );

    // 2. IEEE-1241 tone metrics (SNR, THD, SFDR, ENOB)
    let metrics = analyze_tone_spectrum(&signal, fs, ToneMetricsOptions::coherent())?;
    println!(
        "Tone @ {:.1} Hz: THD = {:.1} dB, SFDR = {:.1} dB, ENOB = {:.2} bits",
        metrics.fundamental_hz, metrics.thd_db, metrics.sfdr_db, metrics.enob
    );

    // 3. Lomb–Scargle on uneven adaptive timestamps with DC bias
    let times: Vec<f64> = (0..256)
        .map(|i| (i as f64) * 0.002 + 0.0004 * ((i as f64) * 1.37).sin())
        .collect();
    let uneven: Vec<f64> = times
        .iter()
        .map(|&t| 0.9 + 1.5 * (TAU * 42.5 * t + 0.3).cos())
        .collect();
    let ls = lomb_scargle(
        &times,
        &uneven,
        &[20.0, 42.5, 65.0],
        true,
        LombScargleNorm::Standard,
    )?;
    println!(
        "Lomb-Scargle normalized peak at 42.5 Hz: {:.6}",
        ls.power[1]
    );

    // 4. Integrated RMS timing jitter from a -120 dBc/Hz phase-noise floor at 1 GHz
    let jitter_s = integrate_ssb_rms_jitter_s(&[10e3_f64, 100e3, 1e6, 10e6], &[-120.0; 4], 1.0e9)?;
    println!("SSB integrated RMS jitter: {:.3} fs", jitter_s * 1e15);

    // 5. Real-time low-latency UPOLS partitioned convolution
    let ir = [0.5_f64, 0.25, 0.125, 0.0625, 0.03125];
    let mut conv = PartitionedConvolver::<f64>::new(&ir, 32)?;
    let mut out_block = [0.0_f64; 32];
    conv.process_block(&signal[..32], &mut out_block)?;
    println!("UPOLS first block output[0] = {:.4}", out_block[0]);

    Ok(())
}
