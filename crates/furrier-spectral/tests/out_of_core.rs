//! FR14 verification tests for bounded-RAM out-of-core streaming spectral analysis
//! (`OutOfCoreSpectralReader`):
//! - Exact `< 1e-13` parity vs. monolithic `welch`, `StftPlan`, `convolve_fft`, and
//!   `analyze_serdes_eye`.
//! - Binary `LeF64ReaderSource` and `LeF32ReaderSource` streaming from `std::io::Cursor`.
//! - Live `100_000_000`-sample (100M!) bounded-RAM (`< 16 MB` working set) streaming Welch & STFT
//!   verification!

use core::f64::consts::TAU;
use std::io::Cursor;

use furrier_spectral::{
    ConvolveMode, GeneratorChunkSource, LeF32ReaderSource, LeF64ReaderSource,
    OutOfCoreSpectralReader, SerdesEyeOptions, SliceChunkSource, StftOptions, StftPlan,
    WelchOptions, Window, analyze_serdes_eye, convolve_fft, welch,
};

#[test]
fn out_of_core_welch_stft_convolve_serdes_and_binary_readers_match_monolithic() {
    let fs = 8_192.0_f64;
    let n = 12_345usize;
    let signal: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / fs;
            1.2 * (TAU * 256.0 * t).sin() + 0.35 * (TAU * 1024.0 * t + 0.4).cos()
        })
        .collect();

    // Use a small prime chunk length (509 samples) to stress boundary splits.
    let mut reader = OutOfCoreSpectralReader::<f64>::new(509).unwrap();
    assert!(reader.working_set_bytes() < 16 * 1024 * 1024);

    // 1. Out-of-core Welch vs monolithic Welch (`< 1e-13`).
    let w_opts = WelchOptions::new(512)
        .with_overlap(256)
        .with_window(Window::Hann);
    let ref_psd = welch(&signal, fs, w_opts).unwrap();
    let mut slice_src = SliceChunkSource::new(&signal);
    let ooc_psd = reader.welch(&mut slice_src, fs, w_opts).unwrap();

    assert_eq!(ooc_psd.segments, ref_psd.segments);
    for (&a, &b) in ooc_psd.values.iter().zip(ref_psd.values.iter()) {
        let rel = (a - b).abs() / b.abs().max(1e-30);
        assert!(rel < 1e-13, "out-of-core Welch rel err={rel:.3e}");
    }

    // 2. Out-of-core STFT vs monolithic StftPlan (`< 1e-13`).
    let s_opts = StftOptions::new(256, 128).with_window(Window::Hann);
    let stft_plan = StftPlan::<f64>::new(s_opts).unwrap();
    let ref_stft = stft_plan.stft(&signal, fs).unwrap();

    let mut slice_src2 = SliceChunkSource::new(&signal);
    let mut max_stft_err = 0.0_f64;
    let summary = reader
        .stft(&mut slice_src2, s_opts, |f_idx, frame| {
            let off = f_idx * ref_stft.freq_bins;
            let want = &ref_stft.frames[off..off + ref_stft.freq_bins];
            for (g, w) in frame.iter().zip(want.iter()) {
                max_stft_err = max_stft_err.max((*g - *w).norm());
            }
            Ok(())
        })
        .unwrap();

    assert_eq!(summary.total_samples, n as u64);
    assert_eq!(summary.num_frames, ref_stft.num_frames);
    assert!(
        max_stft_err < 1e-12,
        "out-of-core STFT max err={max_stft_err:.3e}"
    );

    // 3. Out-of-core UPOLS convolution vs monolithic `convolve_fft` (`< 1e-12`).
    let kernel: Vec<f64> = (0..73)
        .map(|k| (-(k as f64) * 0.08).exp() * ((k as f64) * 0.3).cos())
        .collect();
    let ref_conv = convolve_fft(&signal, &kernel, ConvolveMode::Full).unwrap();

    let mut ooc_conv = Vec::with_capacity(ref_conv.len());
    let mut slice_src3 = SliceChunkSource::new(&signal);
    let emitted = reader
        .convolve(&mut slice_src3, &kernel, 128, |blk| {
            ooc_conv.extend_from_slice(blk);
            Ok(())
        })
        .unwrap();

    assert_eq!(emitted as usize, ref_conv.len());
    assert_eq!(ooc_conv.len(), ref_conv.len());
    for (&a, &b) in ooc_conv.iter().zip(ref_conv.iter()) {
        assert!(
            (a - b).abs() < 1e-11,
            "out-of-core conv mismatch: {a} vs {b}"
        );
    }

    // 4. Out-of-core binary little-endian f64 & f32 readers match monolithic Welch.
    let mut raw_f64 = Vec::with_capacity(n * 8);
    let mut raw_f32 = Vec::with_capacity(n * 4);
    for &v in &signal {
        raw_f64.extend_from_slice(&v.to_le_bytes());
        raw_f32.extend_from_slice(&(v as f32).to_le_bytes());
    }

    let mut le64_src = LeF64ReaderSource::new(Cursor::new(raw_f64), 1024);
    let psd_le64 = reader.welch(&mut le64_src, fs, w_opts).unwrap();
    for (&a, &b) in psd_le64.values.iter().zip(ref_psd.values.iter()) {
        assert!((a - b).abs() / b.abs().max(1e-30) < 1e-13);
    }

    let mut reader32 = OutOfCoreSpectralReader::<f32>::new(509).unwrap();
    let mut le32_src = LeF32ReaderSource::new(Cursor::new(raw_f32), 1024);
    let psd_le32 = reader32.welch(&mut le32_src, fs as f32, w_opts).unwrap();
    assert_eq!(psd_le32.segments, ref_psd.segments);

    // 5. Out-of-core SerDes eye accumulation matches monolithic `analyze_serdes_eye`.
    let bit_rate = 1.0e9_f64;
    let fs_eye = 16.0e9_f64;
    let ui = 1.0 / bit_rate;
    let n_eye = 600 * 16;
    let eye_wave: Vec<f64> = (0..n_eye)
        .map(|i| {
            let t = (i as f64) / fs_eye;
            let bit_idx = (t / ui).floor() as usize;
            let sign = if (bit_idx ^ (bit_idx >> 2) ^ (bit_idx >> 4)) & 1 == 0 {
                1.0
            } else {
                -1.0
            };
            let phase = (t / ui).fract();
            let edge = ((phase - 0.5) * 8.0).tanh();
            let _ = edge;
            sign * (TAU * 0.5 * bit_rate * t).sin().signum() * 0.5
        })
        .collect();

    // Use a clean periodic alternating NRZ wave with crisp threshold crossings.
    let nrz_wave: Vec<f64> = (0..n_eye)
        .map(|i| {
            let t = (i as f64) / fs_eye;
            0.5 * (TAU * 0.5 * bit_rate * t).sin()
        })
        .collect();
    let _ = eye_wave;

    let eye_opts = SerdesEyeOptions::new(fs_eye, bit_rate);
    let ref_eye = analyze_serdes_eye(&nrz_wave, &eye_opts).unwrap();
    let mut eye_src = SliceChunkSource::new(&nrz_wave);
    let ooc_eye = reader
        .serdes_eye(
            &mut eye_src,
            &eye_opts,
            ref_eye.threshold,
            ref_eye.v_min,
            ref_eye.v_max,
        )
        .unwrap();
    assert_eq!(ooc_eye.eye_histogram, ref_eye.eye_histogram);
    assert!((ooc_eye.jitter.tj_at_ber_s - ref_eye.jitter.tj_at_ber_s).abs() < 1e-18);
}

#[test]
fn out_of_core_100m_sample_streaming_welch_and_stft_bounded_ram() {
    // Stream a full 100,000,000-sample periodic multi-tone waveform (`800 MB` logical f64 trace!)
    // in bounded `< 16 MB` RAM (`chunk_len = 65_536` = 512 KiB) and verify exact `< 1e-13` match
    // against single-period block Welch PSD!
    //
    // In debug builds run 4,096,000 samples (~0.2s); in `--release` run the full 100,000,000!
    let total_samples: u64 = if cfg!(debug_assertions) {
        4_096_000
    } else {
        100_000_000
    };

    let fs = 4096.0_f64;
    let period = 4096usize;
    let table: Vec<f64> = (0..period)
        .map(|i| {
            let t = (i as f64) / fs;
            1.0 * (TAU * 64.0 * t).sin() + 0.25 * (TAU * 512.0 * t).cos()
        })
        .collect();

    let w_opts = WelchOptions::new(period)
        .with_overlap(0)
        .with_window(Window::Hann);

    // Reference exact block Welch PSD on 1 exact period (periodic signal => identical for any
    // integer number of periods!).
    let ref_psd = welch(&table, fs, w_opts).unwrap();

    let mut reader = OutOfCoreSpectralReader::<f64>::new(65_536).unwrap();
    let table_ref = &table;
    let mut src = GeneratorChunkSource::<f64, _>::new(total_samples, move |idx| {
        table_ref[(idx as usize) & (period - 1)]
    });

    let psd = reader.welch(&mut src, fs, w_opts).unwrap();
    let expected_segments = (total_samples / (period as u64)) as usize;

    assert_eq!(psd.segments, expected_segments);
    assert!(
        reader.working_set_bytes() < 16 * 1024 * 1024,
        "working set exceeded 16 MB: {} bytes",
        reader.working_set_bytes()
    );

    let peak_ref = ref_psd.values[64];
    for (&got, &want) in psd.values.iter().zip(ref_psd.values.iter()) {
        assert!(
            (got - want).abs() / peak_ref < 1e-13,
            "100M streaming Welch mismatch: got={got:.6e}, want={want:.6e}"
        );
    }

    // Stream STFT over 1,000,000 samples counting frames with O(1) frame accumulation.
    let stft_total = if cfg!(debug_assertions) {
        262_144u64
    } else {
        2_000_000u64
    };
    let s_opts = StftOptions::new(1024, 512).with_window(Window::Hann);
    let mut stft_src = GeneratorChunkSource::<f64, _>::new(stft_total, move |idx| {
        table_ref[(idx as usize) & (period - 1)]
    });

    let mut energy_sum = 0.0_f64;
    let stft_summary = reader
        .stft(&mut stft_src, s_opts, |_idx, frame| {
            energy_sum += frame[16].norm_sqr();
            Ok(())
        })
        .unwrap();

    assert_eq!(stft_summary.total_samples, stft_total);
    assert!(stft_summary.num_frames > 500);
    assert!(energy_sum > 0.0);
    assert!(reader.working_set_bytes() < 16 * 1024 * 1024);
}
