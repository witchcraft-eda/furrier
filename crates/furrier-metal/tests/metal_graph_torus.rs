//! Integration tests for `MetalFftGraph`, transient aliasing, STFT/Welch, and Harmonic Balance tori.

use std::f64::consts::TAU;

use broomstick_complex::{Complex32, Complex64};
use furrier_core::{DctNorm, DctType, Direction, DstType, Normalization};
use furrier_metal::{
    GraphScratch, MetalContext, MetalConvolver, MetalDctPlan, MetalDctPlan2D, MetalDstPlan,
    MetalDstPlan2D, MetalError, MetalFftError, MetalFftGraph, MetalFftPlan, MetalFftPlan2D,
    MetalFftPlan3D, MetalRfftPlan, MetalRfftPlan2D, MetalRfftPlan3D, MetalStftPlan, MetalTorusPlan,
    MetalTorusPlanNd, MetalTorusTruncation, MetalWelchPlan, MetalWorkspace, SharedMetalBuffer,
    ds_to_f64, f64_to_ds,
};

fn require_or_skip_metal() -> Option<&'static MetalContext> {
    match MetalContext::global() {
        Some(ctx) => Some(ctx),
        None => {
            if std::env::var_os("FURRIER_REQUIRE_METAL").is_some() {
                panic!("FURRIER_REQUIRE_METAL is set, but MetalContext::global() is unavailable");
            }

            None
        }
    }
}

fn rel_err_f32(a: &[f32], b: &[f32]) -> f64 {
    let norm = b
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let err = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        .sqrt();

    err / norm
}

fn rel_err_f64(a: &[f64], b: &[f64]) -> f64 {
    let norm = b.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1.0);

    let err = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt();

    err / norm
}

fn rel_err_c32(a: &[Complex32], b: &[Complex32]) -> f64 {
    let norm = b
        .iter()
        .map(|z| f64::from(z.re).powi(2) + f64::from(z.im).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let err = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dr = f64::from(x.re) - f64::from(y.re);
            let di = f64::from(x.im) - f64::from(y.im);
            dr * dr + di * di
        })
        .sum::<f64>()
        .sqrt();

    err / norm
}

fn rel_err_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    let norm = b
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt()
        .max(1.0);

    let err = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let dr = x.re - y.re;
            let di = x.im - y.im;
            dr * dr + di * di
        })
        .sum::<f64>()
        .sqrt();

    err / norm
}

fn upload_c32(src: &[Complex32], dst: &mut SharedMetalBuffer) {
    for (slot, z) in dst
        .as_mut_slice::<[f32; 2]>(src.len())
        .iter_mut()
        .zip(src.iter())
    {
        *slot = [z.re, z.im];
    }
}

fn download_c32(src: &SharedMetalBuffer, len: usize) -> Vec<Complex32> {
    src.as_slice::<[f32; 2]>(len)
        .iter()
        .map(|&[re, im]| Complex32::new(re, im))
        .collect()
}

fn upload_c64_ds(src: &[Complex64], dst: &mut SharedMetalBuffer) {
    for (slot, z) in dst
        .as_mut_slice::<[f32; 4]>(src.len())
        .iter_mut()
        .zip(src.iter())
    {
        let r = f64_to_ds(z.re);
        let i = f64_to_ds(z.im);
        *slot = [r[0], r[1], i[0], i[1]];
    }
}

fn download_c64_ds(src: &SharedMetalBuffer, len: usize) -> Vec<Complex64> {
    src.as_slice::<[f32; 4]>(len)
        .iter()
        .map(|&v| Complex64::new(ds_to_f64([v[0], v[1]]), ds_to_f64([v[2], v[3]])))
        .collect()
}

fn upload_f64_ds(src: &[f64], dst: &mut SharedMetalBuffer) {
    for (slot, &x) in dst
        .as_mut_slice::<[f32; 2]>(src.len())
        .iter_mut()
        .zip(src.iter())
    {
        *slot = f64_to_ds(x);
    }
}

fn download_f64_ds(src: &SharedMetalBuffer, len: usize) -> Vec<f64> {
    src.as_slice::<[f32; 2]>(len)
        .iter()
        .map(|&v| ds_to_f64(v))
        .collect()
}

#[test]
fn graph_chains_1d_fft_and_rfft_single_command_buffer_f32_and_f64() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    // --- f32 Stockham 1D FFT forward -> inverse + RFFT forward -> inverse in ONE graph ---
    let n = 2048;
    let batch = 4;
    let fft32 = MetalFftPlan::<f32>::new(n).unwrap();
    let rfft32 = MetalRfftPlan::<f32>::new(512).unwrap();

    let orig_c32: Vec<Complex32> = (0..batch * n)
        .map(|i| {
            let t = (i as f64) * 0.13 + 0.2;
            Complex32::new(t.sin() as f32, (t * 0.7).cos() as f32)
        })
        .collect();
    let orig_r32: Vec<f32> = (0..batch * 512)
        .map(|i| ((i as f64) * 0.19 - 0.4).sin() as f32)
        .collect();

    let mut c_buf = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
    let mut r_in = ctx.alloc_shared::<f32>(batch * 512).unwrap();
    let r_spec = ctx
        .alloc_shared::<[f32; 2]>(batch * rfft32.spectrum_len())
        .unwrap();
    let r_out = ctx.alloc_shared::<f32>(batch * 512).unwrap();
    let scratch_sz = fft32
        .scratch_bytes(batch)
        .max(rfft32.scratch_bytes(batch))
        .max(256);
    let scratch = ctx.alloc_shared_bytes(scratch_sz).unwrap();

    upload_c32(&orig_c32, &mut c_buf);
    r_in.as_mut_slice::<f32>(batch * 512)
        .copy_from_slice(&orig_r32);

    let mut graph = MetalFftGraph::new().unwrap();
    assert!(graph.is_empty());

    fft32
        .encode_shared(
            &c_buf,
            Some(&scratch),
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
    fft32
        .encode_shared(
            &c_buf,
            Some(&scratch),
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();
    rfft32
        .encode_forward_shared(&r_in, &r_spec, Some(&scratch), batch, &mut graph)
        .unwrap();
    rfft32
        .encode_inverse_shared(
            &r_spec,
            &r_out,
            Some(&scratch),
            batch,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

    // All four ops (`N=2048` FP32 C2C and `N=512` FP32 RFFT/IRFFT) execute as single-pass SRAM kernels.
    assert_eq!(graph.pass_count(), 4);
    assert!(!graph.is_empty());

    // Execute twice to verify graph replayability, then execute_and_clear.
    // SAFETY: No CPU references to GPU buffers are active during execution.
    unsafe { graph.execute().unwrap() };

    let c_back = download_c32(&c_buf, batch * n);
    let r_back = r_out.as_slice::<f32>(batch * 512).to_vec();
    assert!(rel_err_c32(&c_back, &orig_c32) < 1e-4);
    assert!(rel_err_f32(&r_back, &orig_r32) < 1e-4);

    // Re-execute the already-recorded graph (c_buf round-trips again cleanly) and clear.
    // SAFETY: No CPU references to GPU buffers are active during execution.
    unsafe { graph.execute_and_clear().unwrap() };
    assert!(graph.is_empty());
    assert_eq!(graph.pass_count(), 0);

    let c_back2 = download_c32(&c_buf, batch * n);
    assert!(rel_err_c32(&c_back2, &orig_c32) < 2e-4);

    // --- f64 DS Bluestein prime N=97 1D FFT + odd RFFT N=45 in ONE graph ---
    let fft64 = MetalFftPlan::<f64>::new(97).unwrap();
    let rfft64 = MetalRfftPlan::<f64>::new(45).unwrap();
    let batch64 = 3;

    let orig_c64: Vec<Complex64> = (0..batch64 * 97)
        .map(|i| {
            let t = (i as f64) * 0.27 + 0.1;
            Complex64::new(t.sin(), (t * 1.3).cos())
        })
        .collect();
    let orig_r64: Vec<f64> = (0..batch64 * 45)
        .map(|i| ((i as f64) * 0.31 - 0.5).cos())
        .collect();

    let mut c64_buf = ctx.alloc_shared::<[f32; 4]>(batch64 * 97).unwrap();
    let mut r64_in = ctx.alloc_shared::<[f32; 2]>(batch64 * 45).unwrap();
    let r64_spec = ctx
        .alloc_shared::<[f32; 4]>(batch64 * rfft64.spectrum_len())
        .unwrap();
    let r64_out = ctx.alloc_shared::<[f32; 2]>(batch64 * 45).unwrap();
    let sb64 = fft64
        .scratch_bytes(batch64)
        .max(rfft64.scratch_bytes(batch64));
    let scratch64 = ctx.alloc_shared_bytes(sb64.max(256)).unwrap();

    upload_c64_ds(&orig_c64, &mut c64_buf);
    upload_f64_ds(&orig_r64, &mut r64_in);

    let mut graph64 = MetalFftGraph::with_context(ctx);
    fft64
        .encode_shared(
            &c64_buf,
            Some(&scratch64),
            batch64,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph64,
        )
        .unwrap();
    fft64
        .encode_shared(
            &c64_buf,
            Some(&scratch64),
            batch64,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph64,
        )
        .unwrap();
    rfft64
        .encode_forward_shared(&r64_in, &r64_spec, Some(&scratch64), batch64, &mut graph64)
        .unwrap();
    rfft64
        .encode_inverse_shared(
            &r64_spec,
            &r64_out,
            Some(&scratch64),
            batch64,
            Normalization::Normalized,
            &mut graph64,
        )
        .unwrap();

    assert!(graph64.pass_count() > 6);

    // SAFETY: No CPU references to GPU buffers are active during execution.
    unsafe { graph64.execute().unwrap() };

    let c64_back = download_c64_ds(&c64_buf, batch64 * 97);
    let r64_back = download_f64_ds(&r64_out, batch64 * 45);
    assert!(rel_err_c64(&c64_back, &orig_c64) < 1e-11);
    assert!(rel_err_f64(&r64_back, &orig_r64) < 1e-11);
}

#[test]
fn graph_chains_2d_and_3d_fft_rfft_single_command_buffer() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let fft2d = MetalFftPlan2D::<f64>::new(12, 16).unwrap();
    let rfft2d = MetalRfftPlan2D::<f64>::new(10, 14).unwrap();
    let fft3d = MetalFftPlan3D::<f64>::new(4, 6, 8).unwrap();
    let rfft3d = MetalRfftPlan3D::<f32>::new(4, 6, 10).unwrap();

    let batch = 2;

    let orig_2dc: Vec<Complex64> = (0..batch * 12 * 16)
        .map(|i| Complex64::new(((i as f64) * 0.21).sin(), ((i as f64) * 0.37).cos()))
        .collect();
    let orig_2dr: Vec<f64> = (0..batch * 10 * 14)
        .map(|i| ((i as f64) * 0.17 + 0.3).sin())
        .collect();
    let orig_3dc: Vec<Complex64> = (0..batch * 4 * 6 * 8)
        .map(|i| Complex64::new(((i as f64) * 0.11).cos(), ((i as f64) * 0.29).sin()))
        .collect();
    let orig_3dr: Vec<f32> = (0..batch * 4 * 6 * 10)
        .map(|i| ((i as f64) * 0.23 - 0.2).sin() as f32)
        .collect();

    let mut b2c = ctx.alloc_shared::<[f32; 4]>(orig_2dc.len()).unwrap();
    let mut b2r_in = ctx.alloc_shared::<[f32; 2]>(orig_2dr.len()).unwrap();
    let (sr2, sc2) = rfft2d.spectrum_shape();
    let b2r_spec = ctx.alloc_shared::<[f32; 4]>(batch * sr2 * sc2).unwrap();
    let b2r_out = ctx.alloc_shared::<[f32; 2]>(orig_2dr.len()).unwrap();

    let mut b3c = ctx.alloc_shared::<[f32; 4]>(orig_3dc.len()).unwrap();
    let mut b3r_in = ctx.alloc_shared::<f32>(orig_3dr.len()).unwrap();
    let (s0, s1, s2) = rfft3d.spectrum_shape();
    let b3r_spec = ctx.alloc_shared::<[f32; 2]>(batch * s0 * s1 * s2).unwrap();
    let b3r_out = ctx.alloc_shared::<f32>(orig_3dr.len()).unwrap();

    let max_sb = fft2d
        .scratch_bytes(batch)
        .max(rfft2d.scratch_bytes(batch))
        .max(fft3d.scratch_bytes(batch))
        .max(rfft3d.scratch_bytes(batch));
    let scratch = ctx.alloc_shared_bytes(max_sb.max(256)).unwrap();

    upload_c64_ds(&orig_2dc, &mut b2c);
    upload_f64_ds(&orig_2dr, &mut b2r_in);
    upload_c64_ds(&orig_3dc, &mut b3c);
    b3r_in
        .as_mut_slice::<f32>(orig_3dr.len())
        .copy_from_slice(&orig_3dr);

    let mut graph = MetalFftGraph::new().unwrap();

    fft2d
        .encode_shared(
            &b2c,
            Some(&scratch),
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
    fft2d
        .encode_shared(
            &b2c,
            Some(&scratch),
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

    rfft2d
        .encode_forward_shared(&b2r_in, &b2r_spec, Some(&scratch), batch, &mut graph)
        .unwrap();
    rfft2d
        .encode_inverse_shared(
            &b2r_spec,
            &b2r_out,
            Some(&scratch),
            batch,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

    fft3d
        .encode_shared(
            &b3c,
            Some(&scratch),
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
    fft3d
        .encode_shared(
            &b3c,
            Some(&scratch),
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

    rfft3d
        .encode_forward_shared(&b3r_in, &b3r_spec, Some(&scratch), batch, &mut graph)
        .unwrap();
    rfft3d
        .encode_inverse_shared(
            &b3r_spec,
            &b3r_out,
            Some(&scratch),
            batch,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

    assert!(graph.pass_count() > 20);

    // SAFETY: No CPU references to GPU buffers are active during execution.
    unsafe { graph.execute().unwrap() };

    assert!(rel_err_c64(&download_c64_ds(&b2c, orig_2dc.len()), &orig_2dc) < 1e-11);
    assert!(rel_err_f64(&download_f64_ds(&b2r_out, orig_2dr.len()), &orig_2dr) < 1e-11);
    assert!(rel_err_c64(&download_c64_ds(&b3c, orig_3dc.len()), &orig_3dc) < 1e-11);
    assert!(rel_err_f32(b3r_out.as_slice::<f32>(orig_3dr.len()), &orig_3dr) < 1e-4);
}

#[test]
fn graph_chains_dct_dst_convolver_stft_welch_single_command_buffer() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    // --- DCT-II -> DCT-III in-place + DST-II -> DST-III + 2D DCT/DST + Convolver + STFT + Welch ---
    let batch = 3;
    let n = 32;

    let dct2 = MetalDctPlan::<f64>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
    let dct3 = MetalDctPlan::<f64>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
    let dst2 = MetalDstPlan::<f64>::new(n, DstType::Type2, DctNorm::Ortho).unwrap();
    let dst3 = MetalDstPlan::<f64>::new(n, DstType::Type3, DctNorm::Ortho).unwrap();
    let dct2d_fwd = MetalDctPlan2D::<f64>::new(8, 12, DctType::Type2, DctNorm::Ortho).unwrap();
    let dct2d_inv = MetalDctPlan2D::<f64>::new(8, 12, DctType::Type3, DctNorm::Ortho).unwrap();
    let dst2d_fwd = MetalDstPlan2D::<f64>::new(8, 12, DstType::Type2, DctNorm::Ortho).unwrap();
    let dst2d_inv = MetalDstPlan2D::<f64>::new(8, 12, DstType::Type3, DctNorm::Ortho).unwrap();

    let kernel = [0.25_f64, -0.5, 1.0, 0.75, -0.25];
    let conv = MetalConvolver::<f64>::new(24, &kernel).unwrap();

    let win: Vec<f64> = (0..64)
        .map(|i| 0.5 - 0.5 * (TAU * (i as f64) / 64.0).cos())
        .collect();
    let stft = MetalStftPlan::<f64>::new(&win, 32, 64, true).unwrap();
    let welch = MetalWelchPlan::<f64>::new(&win, 32, 64, true, true).unwrap();

    let orig_dct: Vec<f64> = (0..batch * n).map(|i| ((i as f64) * 0.37).sin()).collect();
    let orig_dst: Vec<f64> = (0..batch * n).map(|i| ((i as f64) * 0.29).cos()).collect();
    let orig_2d: Vec<f64> = (0..batch * 8 * 12)
        .map(|i| ((i as f64) * 0.19).sin())
        .collect();
    let sig_conv: Vec<f64> = (0..24).map(|i| ((i as f64) * 0.41).sin()).collect();
    let sig_spec: Vec<f64> = (0..256)
        .map(|i| {
            let t = i as f64;
            (TAU * 7.0 * t / 64.0).cos() + 0.35 * (TAU * 19.0 * t / 64.0).sin()
        })
        .collect();

    let expected_conv = conv.convolve(&sig_conv).unwrap();
    let expected_corr = conv.correlate(&sig_conv).unwrap();
    let expected_stft = stft.stft(&sig_spec).unwrap();
    let expected_psd = welch.psd(&sig_spec, 1024.0, true).unwrap();

    let mut b_dct = ctx.alloc_shared::<[f32; 2]>(orig_dct.len()).unwrap();
    let mut b_dst = ctx.alloc_shared::<[f32; 2]>(orig_dst.len()).unwrap();
    let mut b_dct2d = ctx.alloc_shared::<[f32; 2]>(orig_2d.len()).unwrap();
    let mut b_dst2d = ctx.alloc_shared::<[f32; 2]>(orig_2d.len()).unwrap();

    let mut padded_conv = vec![0.0_f64; conv.nfft()];
    padded_conv[..24].copy_from_slice(&sig_conv);
    let mut b_conv = ctx.alloc_shared::<[f32; 2]>(conv.nfft()).unwrap();
    let mut b_corr = ctx.alloc_shared::<[f32; 2]>(conv.nfft()).unwrap();

    let mut b_sig_spec = ctx.alloc_shared::<[f32; 2]>(sig_spec.len()).unwrap();
    let b_stft_out = ctx
        .alloc_shared::<[f32; 4]>(stft.frame_count(sig_spec.len()) * stft.freq_bins())
        .unwrap();
    let b_psd_out = ctx.alloc_shared::<[f32; 2]>(welch.bins()).unwrap();

    upload_f64_ds(&orig_dct, &mut b_dct);
    upload_f64_ds(&orig_dst, &mut b_dst);
    upload_f64_ds(&orig_2d, &mut b_dct2d);
    upload_f64_ds(&orig_2d, &mut b_dst2d);
    upload_f64_ds(&padded_conv, &mut b_conv);
    upload_f64_ds(&padded_conv, &mut b_corr);
    upload_f64_ds(&sig_spec, &mut b_sig_spec);

    let max_sb = [
        dct2.scratch_bytes(batch),
        dct3.scratch_bytes(batch),
        dst2.scratch_bytes(batch),
        dst3.scratch_bytes(batch),
        dct2d_fwd.scratch_bytes(batch),
        dct2d_inv.scratch_bytes(batch),
        dst2d_fwd.scratch_bytes(batch),
        dst2d_inv.scratch_bytes(batch),
        conv.scratch_bytes(1),
        stft.scratch_bytes(sig_spec.len(), 1),
        welch.scratch_bytes(sig_spec.len(), 1),
    ]
    .into_iter()
    .max()
    .unwrap();
    let scratch = ctx.alloc_shared_bytes(max_sb).unwrap();

    let mut graph = MetalFftGraph::new().unwrap();

    // In-place DCT-II -> DCT-III and DST-II -> DST-III chaining on same buffers!
    dct2.encode_shared(&b_dct, &b_dct, &scratch, batch, &mut graph)
        .unwrap();
    dct3.encode_shared(&b_dct, &b_dct, &scratch, batch, &mut graph)
        .unwrap();
    dst2.encode_shared(&b_dst, &b_dst, &scratch, batch, &mut graph)
        .unwrap();
    dst3.encode_shared(&b_dst, &b_dst, &scratch, batch, &mut graph)
        .unwrap();
    dct2d_fwd
        .encode_shared(&b_dct2d, &b_dct2d, &scratch, batch, &mut graph)
        .unwrap();
    dct2d_inv
        .encode_shared(&b_dct2d, &b_dct2d, &scratch, batch, &mut graph)
        .unwrap();
    dst2d_fwd
        .encode_shared(&b_dst2d, &b_dst2d, &scratch, batch, &mut graph)
        .unwrap();
    dst2d_inv
        .encode_shared(&b_dst2d, &b_dst2d, &scratch, batch, &mut graph)
        .unwrap();

    conv.encode_convolve_shared(&b_conv, &scratch, 1, &mut graph)
        .unwrap();
    conv.encode_correlate_shared(&b_corr, &scratch, 1, &mut graph)
        .unwrap();

    stft.encode_stft_shared(
        &b_sig_spec,
        &b_stft_out,
        &scratch,
        sig_spec.len(),
        1,
        &mut graph,
    )
    .unwrap();
    welch
        .encode_psd_shared(
            &b_sig_spec,
            &b_psd_out,
            &scratch,
            sig_spec.len(),
            1,
            1024.0,
            true,
            &mut graph,
        )
        .unwrap();

    assert!(graph.pass_count() > 30);

    // SAFETY: No CPU references to GPU buffers are active during execution.
    unsafe { graph.execute().unwrap() };

    assert!(rel_err_f64(&download_f64_ds(&b_dct, orig_dct.len()), &orig_dct) < 1e-11);
    assert!(rel_err_f64(&download_f64_ds(&b_dst, orig_dst.len()), &orig_dst) < 1e-11);
    assert!(rel_err_f64(&download_f64_ds(&b_dct2d, orig_2d.len()), &orig_2d) < 1e-11);
    assert!(rel_err_f64(&download_f64_ds(&b_dst2d, orig_2d.len()), &orig_2d) < 1e-11);

    let got_conv = download_f64_ds(&b_conv, conv.output_len());
    let got_corr = download_f64_ds(&b_corr, conv.output_len());
    let got_stft = download_c64_ds(&b_stft_out, expected_stft.len());
    let got_psd = download_f64_ds(&b_psd_out, expected_psd.len());

    assert!(rel_err_f64(&got_conv, &expected_conv) < 1e-11);
    assert!(rel_err_f64(&got_corr, &expected_corr) < 1e-11);
    assert!(rel_err_c64(&got_stft, &expected_stft) < 1e-11);
    assert!(rel_err_f64(&got_psd, &expected_psd) < 1e-11);
}

#[test]
fn graph_rejects_aliased_scratch_and_undersized_buffers() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    // `N = 8192` FP32 uses multi-stage Stockham and requires global scratch.
    let plan = MetalFftPlan::<f32>::new(8192).unwrap();
    let buf = ctx.alloc_shared::<[f32; 2]>(8192).unwrap();
    let tiny = ctx.alloc_shared::<[f32; 2]>(4).unwrap();
    let mut graph = MetalFftGraph::new().unwrap();

    let err_alias = plan
        .encode_shared(
            &buf,
            Some(&buf),
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap_err();
    assert!(matches!(
        err_alias,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));

    let err_tiny = plan
        .encode_shared(
            &tiny,
            Some(&buf),
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap_err();
    assert!(matches!(
        err_tiny,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));
    assert!(graph.is_empty());

    let rfft = MetalRfftPlan::<f32>::new(64).unwrap();
    let rbuf = ctx.alloc_shared::<f32>(128).unwrap();
    let err_rfft_alias = rfft
        .encode_forward_shared(&rbuf, &rbuf, None, 1, &mut graph)
        .unwrap_err();
    assert!(matches!(
        err_rfft_alias,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));
}

fn direct_torus_2d_oracle(
    tones: &[(i32, i32)],
    spec: &[Complex64],
    s1: usize,
    s2: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; s1 * s2];

    for n1 in 0..s1 {
        let th1 = TAU * (n1 as f64) / (s1 as f64);

        for n2 in 0..s2 {
            let th2 = TAU * (n2 as f64) / (s2 as f64);
            let mut sum = spec[0].re;

            for (t, &(k1, k2)) in tones.iter().enumerate().skip(1) {
                let phase = (k1 as f64) * th1 + (k2 as f64) * th2;
                let (s, c) = phase.sin_cos();
                let z = spec[t];
                sum += 2.0 * (z.re * c - z.im * s);
            }

            out[n1 * s2 + n2] = sum;
        }
    }

    out
}

fn direct_torus_3d_oracle(plan: &MetalTorusPlanNd<f64>, spec: &[Complex64]) -> Vec<f64> {
    let shape = plan.grid_shape();
    let (s0, s1, s2) = (shape[0], shape[1], shape[2]);
    let mut out = vec![0.0_f64; s0 * s1 * s2];

    for n0 in 0..s0 {
        let th0 = TAU * (n0 as f64) / (s0 as f64);

        for n1 in 0..s1 {
            let th1 = TAU * (n1 as f64) / (s1 as f64);

            for n2 in 0..s2 {
                let th2 = TAU * (n2 as f64) / (s2 as f64);
                let mut sum = spec[0].re;

                for (t, &z) in spec.iter().enumerate().take(plan.num_tones()).skip(1) {
                    let kv = plan.tone_indices(t);
                    let phase = (kv[0] as f64) * th0 + (kv[1] as f64) * th1 + (kv[2] as f64) * th2;
                    let (s, c) = phase.sin_cos();
                    sum += 2.0 * (z.re * c - z.im * s);
                }

                out[(n0 * s1 + n1) * s2 + n2] = sum;
            }
        }
    }

    out
}

#[test]
fn torus_one_tone_and_two_tone_roundtrip_and_oracle_f32_and_f64() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let batch = 8;
    let mut ws = MetalWorkspace::new().unwrap();

    // --- 1-tone (f64 DS and f32) ---
    let p1_64 = MetalTorusPlan::<f64>::one_tone(1.0e9, 7, 2).unwrap();
    let p1_32 = MetalTorusPlan::<f32>::one_tone(1.0e9, 7, 2).unwrap();
    assert_eq!(p1_64.grid_shape(), p1_32.grid_shape());
    assert_eq!(p1_64.grid_shape().1, 1);
    assert_eq!(p1_64.num_tones(), 8);
    assert_eq!(p1_64.tones()[0], (0, 0));

    let k1 = p1_64.num_tones();
    let s1 = p1_64.num_samples();
    let specs_64: Vec<Complex64> = (0..batch * k1)
        .map(|i| {
            let t = i % k1;
            if t == 0 {
                Complex64::new(((i as f64) * 0.37).cos(), 0.0)
            } else {
                Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.41).cos())
            }
        })
        .collect();
    let specs_32: Vec<Complex32> = specs_64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();

    let mut samples_64 = vec![0.0_f64; batch * s1];
    let mut back_64 = vec![Complex64::new(0.0, 0.0); batch * k1];
    p1_64
        .ifft_real_batch_with(&specs_64, &mut samples_64, &mut ws)
        .unwrap();
    p1_64
        .fft_real_batch_with(&samples_64, &mut back_64, &mut ws)
        .unwrap();
    assert!(rel_err_c64(&back_64, &specs_64) < 1e-11);

    let oracle_1d = direct_torus_2d_oracle(p1_64.tones(), &specs_64[..k1], s1, 1);
    assert!(rel_err_f64(&samples_64[..s1], &oracle_1d) < 1e-11);

    let mut samples_32 = vec![0.0_f32; batch * s1];
    let mut back_32 = vec![Complex32::new(0.0, 0.0); batch * k1];
    p1_32
        .ifft_real_batch_with(&specs_32, &mut samples_32, &mut ws)
        .unwrap();
    p1_32
        .fft_real_batch_with(&samples_32, &mut back_32, &mut ws)
        .unwrap();
    assert!(rel_err_c32(&back_32, &specs_32) < 1e-4);

    // --- 2-tone Box and Diamond (f64 DS and f32) ---
    for trunc in [MetalTorusTruncation::Box, MetalTorusTruncation::Diamond] {
        let p2_64 = MetalTorusPlan::<f64>::two_tone(1.0e9, 5, 1.03e9, 3, trunc, 2).unwrap();
        let p2_32 = MetalTorusPlan::<f32>::two_tone(1.0e9, 5, 1.03e9, 3, trunc, 2).unwrap();

        let kt = p2_64.num_tones();
        let ns = p2_64.num_samples();
        let (g1, g2) = p2_64.grid_shape();
        assert_eq!(g1 * g2, ns);
        assert_eq!(p2_64.tones().len(), kt);
        assert_eq!(p2_64.freqs_hz().len(), kt);
        assert_eq!(p2_64.omegas().len(), kt);

        // Include non-zero imaginary on DC in input to verify Dc0 strips it cleanly.
        let mut s_in_64: Vec<Complex64> = (0..batch * kt)
            .map(|i| {
                let t = i % kt;
                if t == 0 {
                    Complex64::new(((i as f64) * 0.19 + 0.5).sin(), 0.0)
                } else {
                    Complex64::new(((i as f64) * 0.31).cos(), ((i as f64) * 0.53).sin())
                }
            })
            .collect();
        let expected_64 = s_in_64.clone();
        s_in_64[0].im = 123.456;

        let mut samp_64 = vec![0.0_f64; batch * ns];
        let mut rt_64 = vec![Complex64::new(0.0, 0.0); batch * kt];
        p2_64
            .ifft_real_batch_with(&s_in_64, &mut samp_64, &mut ws)
            .unwrap();
        p2_64
            .fft_real_batch_with(&samp_64, &mut rt_64, &mut ws)
            .unwrap();

        assert_eq!(rt_64[0].im, 0.0);
        assert!(
            rel_err_c64(&rt_64, &expected_64) < 1e-11,
            "2-tone {trunc:?} f64 DS round-trip failed"
        );

        let oracle = direct_torus_2d_oracle(p2_64.tones(), &expected_64[..kt], g1, g2);
        assert!(
            rel_err_f64(&samp_64[..ns], &oracle) < 1e-11,
            "2-tone {trunc:?} f64 DS oracle mismatch"
        );

        // Verify zero-copy *_shared API directly on SharedMetalBuffers.
        let mut gpu_spec = ctx.alloc_shared::<[f32; 4]>(batch * kt).unwrap();
        let mut gpu_samples = ctx.alloc_shared::<[f32; 2]>(batch * ns).unwrap();
        let mut gpu_spec_out = ctx.alloc_shared::<[f32; 4]>(batch * kt).unwrap();
        let mut gpu_scratch = ctx.alloc_shared_bytes(p2_64.scratch_bytes(batch)).unwrap();

        upload_c64_ds(&s_in_64, &mut gpu_spec);
        p2_64
            .ifft_real_shared(&gpu_spec, &mut gpu_samples, &mut gpu_scratch, batch)
            .unwrap();
        p2_64
            .fft_real_shared(&mut gpu_samples, &mut gpu_spec_out, &mut gpu_scratch, batch)
            .unwrap();
        assert!(rel_err_c64(&download_c64_ds(&gpu_spec_out, batch * kt), &expected_64) < 1e-11);

        // Verify f32 path as well.
        let s_in_32: Vec<Complex32> = expected_64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let mut samp_32 = vec![0.0_f32; batch * ns];
        let mut rt_32 = vec![Complex32::new(0.0, 0.0); batch * kt];
        p2_32
            .ifft_real_batch_with(&s_in_32, &mut samp_32, &mut ws)
            .unwrap();
        p2_32
            .fft_real_batch_with(&samp_32, &mut rt_32, &mut ws)
            .unwrap();
        assert!(
            rel_err_c32(&rt_32, &s_in_32) < 1e-4,
            "2-tone {trunc:?} f32 round-trip failed"
        );
    }

    // Nonlinear cubic intermodulation check on 2-tone grid: x = cos(th1) + cos(th2)
    // => x^3 has exact 3*f1, 2*f1 - f2, 2*f1 + f2, etc.
    let p_im =
        MetalTorusPlan::<f64>::two_tone(1.0e9, 3, 1.01e9, 3, MetalTorusTruncation::Box, 2).unwrap();
    let mut x_spec = vec![Complex64::new(0.0, 0.0); p_im.num_tones()];
    let idx_10 = p_im.tones().iter().position(|&t| t == (1, 0)).unwrap();
    let idx_01 = p_im.tones().iter().position(|&t| t == (0, 1)).unwrap();
    let idx_im3_lo = p_im.tones().iter().position(|&t| t == (2, -1)).unwrap();
    let idx_im3_hi = p_im.tones().iter().position(|&t| t == (-1, 2)).unwrap();

    // cos(th) = 0.5*e^{i*th} + 0.5*e^{-i*th}
    x_spec[idx_10] = Complex64::new(0.5, 0.0);
    x_spec[idx_01] = Complex64::new(0.5, 0.0);

    let x_time = p_im.ifft_real(&x_spec).unwrap();
    let y_time: Vec<f64> = x_time.iter().map(|&v| v * v * v).collect();
    let y_spec = p_im.fft_real(&y_time).unwrap();

    // For (cos(a) + cos(b))^3:
    // coefficient of cos(2a - b) is 3/4 -> complex tone amplitude = 3/8 = 0.375
    // coefficient of cos(2b - a) is 3/4 -> complex tone amplitude = 3/8 = 0.375
    // coefficient of cos(a) is 9/4 -> complex tone amplitude = 9/8 = 1.125
    assert!((y_spec[idx_im3_lo].re - 0.375).abs() < 1e-11);
    assert!(y_spec[idx_im3_lo].im.abs() < 1e-11);
    assert!((y_spec[idx_im3_hi].re - 0.375).abs() < 1e-11);
    assert!(y_spec[idx_im3_hi].im.abs() < 1e-11);
    assert!((y_spec[idx_10].re - 1.125).abs() < 1e-11);
}

#[test]
fn torus_nd_three_tone_mixer_roundtrip_and_oracle_f32_and_f64() {
    if require_or_skip_metal().is_none() {
        return;
    }

    let batch = 4;
    let mut ws = MetalWorkspace::new().unwrap();

    // Confirm D = 1 and D = 2 match MetalTorusPlan tone sets and grid shapes.
    let p2_std =
        MetalTorusPlan::<f64>::two_tone(1.0e9, 3, 1.07e9, 2, MetalTorusTruncation::Diamond, 2)
            .unwrap();
    let p2_nd =
        MetalTorusPlanNd::<f64>::new(&[1.0e9, 1.07e9], &[3, 2], MetalTorusTruncation::Diamond, 2)
            .unwrap();
    assert_eq!(p2_nd.num_dims(), 2);
    assert_eq!(p2_nd.num_tones(), p2_std.num_tones());
    assert_eq!(
        p2_nd.grid_shape(),
        &[p2_std.grid_shape().0, p2_std.grid_shape().1]
    );
    for (t, &(k1, k2)) in p2_std.tones().iter().enumerate() {
        assert_eq!(p2_nd.tone_indices(t), &[k1, k2]);
    }

    // Confirm D > 3 returns UnsupportedTransform cleanly.
    let err_4d = MetalTorusPlanNd::<f64>::new(
        &[1.0e9, 1.1e9, 1.2e9, 1.3e9],
        &[1, 1, 1, 1],
        MetalTorusTruncation::Diamond,
        2,
    )
    .unwrap_err();
    assert!(matches!(err_4d, MetalFftError::UnsupportedTransform { .. }));

    // 3-tone RF mixer (LO + RF1 + RF2) in both Box and Diamond, f64 DS and f32.
    let freqs = [2.4e9, 2.45e9, 2.46e9];
    let harms = [3, 2, 2];

    for trunc in [MetalTorusTruncation::Box, MetalTorusTruncation::Diamond] {
        let p3_64 = MetalTorusPlanNd::<f64>::new(&freqs, &harms, trunc, 2).unwrap();
        let p3_32 = MetalTorusPlanNd::<f32>::new(&freqs, &harms, trunc, 2).unwrap();

        assert_eq!(p3_64.num_dims(), 3);
        assert_eq!(p3_64.grid_shape(), p3_32.grid_shape());
        assert_eq!(p3_64.num_tones(), p3_32.num_tones());

        let kt = p3_64.num_tones();
        let ns = p3_64.num_samples();

        let specs_64: Vec<Complex64> = (0..batch * kt)
            .map(|i| {
                let t = i % kt;
                if t == 0 {
                    Complex64::new(((i as f64) * 0.13 + 0.25).cos(), 0.0)
                } else {
                    Complex64::new(((i as f64) * 0.29).sin(), ((i as f64) * 0.43).cos())
                }
            })
            .collect();
        let specs_32: Vec<Complex32> = specs_64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();

        let mut samples_64 = vec![0.0_f64; batch * ns];
        let mut back_64 = vec![Complex64::new(0.0, 0.0); batch * kt];
        p3_64
            .ifft_real_batch_with(&specs_64, &mut samples_64, &mut ws)
            .unwrap();
        p3_64
            .fft_real_batch_with(&samples_64, &mut back_64, &mut ws)
            .unwrap();

        assert!(
            rel_err_c64(&back_64, &specs_64) < 1e-11,
            "3-tone {trunc:?} f64 DS round-trip failed"
        );

        let oracle = direct_torus_3d_oracle(&p3_64, &specs_64[..kt]);
        assert!(
            rel_err_f64(&samples_64[..ns], &oracle) < 1e-11,
            "3-tone {trunc:?} f64 DS direct oracle mismatch"
        );

        let mut samples_32 = vec![0.0_f32; batch * ns];
        let mut back_32 = vec![Complex32::new(0.0, 0.0); batch * kt];
        p3_32
            .ifft_real_batch_with(&specs_32, &mut samples_32, &mut ws)
            .unwrap();
        p3_32
            .fft_real_batch_with(&samples_32, &mut back_32, &mut ws)
            .unwrap();

        assert!(
            rel_err_c32(&back_32, &specs_32) < 1e-4,
            "3-tone {trunc:?} f32 round-trip failed"
        );
    }
}

#[test]
fn graph_chains_torus_ifft_and_fft_single_command_buffer() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let batch = 4;
    let t2 = MetalTorusPlan::<f64>::two_tone(1.0e9, 4, 1.05e9, 3, MetalTorusTruncation::Diamond, 2)
        .unwrap();
    let t3 = MetalTorusPlanNd::<f32>::new(
        &[2.0e9, 2.05e9, 2.07e9],
        &[2, 2, 1],
        MetalTorusTruncation::Diamond,
        2,
    )
    .unwrap();

    let s2_in: Vec<Complex64> = (0..batch * t2.num_tones())
        .map(|i| {
            let t = i % t2.num_tones();
            if t == 0 {
                Complex64::new(0.5 + 0.1 * (i as f64), 0.0)
            } else {
                Complex64::new(((i as f64) * 0.37).sin(), ((i as f64) * 0.19).cos())
            }
        })
        .collect();
    let s3_in: Vec<Complex32> = (0..batch * t3.num_tones())
        .map(|i| {
            let t = i % t3.num_tones();
            if t == 0 {
                Complex32::new((0.25 + 0.05 * (i as f64)) as f32, 0.0)
            } else {
                Complex32::new(
                    ((i as f64) * 0.23).cos() as f32,
                    ((i as f64) * 0.41).sin() as f32,
                )
            }
        })
        .collect();

    let mut b2_in = ctx.alloc_shared::<[f32; 4]>(s2_in.len()).unwrap();
    let b2_time = ctx
        .alloc_shared::<[f32; 2]>(batch * t2.num_samples())
        .unwrap();
    let b2_out = ctx.alloc_shared::<[f32; 4]>(s2_in.len()).unwrap();

    let mut b3_in = ctx.alloc_shared::<[f32; 2]>(s3_in.len()).unwrap();
    let b3_time = ctx.alloc_shared::<f32>(batch * t3.num_samples()).unwrap();
    let b3_out = ctx.alloc_shared::<[f32; 2]>(s3_in.len()).unwrap();

    let sb = t2.scratch_bytes(batch).max(t3.scratch_bytes(batch));
    let scratch = ctx.alloc_shared_bytes(sb).unwrap();

    upload_c64_ds(&s2_in, &mut b2_in);
    upload_c32(&s3_in, &mut b3_in);

    let mut graph = MetalFftGraph::new().unwrap();

    t2.encode_ifft_shared(&b2_in, &b2_time, &scratch, batch, &mut graph)
        .unwrap();
    t2.encode_fft_shared(&b2_time, &b2_out, &scratch, batch, &mut graph)
        .unwrap();

    t3.encode_ifft_shared(&b3_in, &b3_time, &scratch, batch, &mut graph)
        .unwrap();
    t3.encode_fft_shared(&b3_time, &b3_out, &scratch, batch, &mut graph)
        .unwrap();

    assert!(graph.pass_count() > 16);

    // SAFETY: No CPU references to GPU buffers are active during execution.
    unsafe { graph.execute().unwrap() };

    let got2 = download_c64_ds(&b2_out, s2_in.len());
    let got3 = download_c32(&b3_out, s3_in.len());

    assert!(rel_err_c64(&got2, &s2_in) < 1e-11);
    assert!(rel_err_c32(&got3, &s3_in) < 1e-4);
}

#[test]
fn high_radix_sram_and_fused_rfft_up_to_4096_f32_and_2048_ds() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    // --- 1D C2C single-pass zero-scratch high-radix SRAM (FP32 up to N=4096, DS up to N=2048) ---
    for &n in &[128usize, 256, 512, 1024, 2048, 4096] {
        let batch = 3;
        let gpu32 = MetalFftPlan::<f32>::new(n).unwrap();
        let cpu32 = furrier_core::FftPlan::<f32>::new(n).unwrap();

        assert_eq!(
            gpu32.scratch_bytes(batch),
            0,
            "FP32 N={n} must use 0 scratch"
        );

        let input32: Vec<Complex32> = (0..batch * n)
            .map(|i| {
                let t = (i as f64) * 0.037 + 0.11;
                Complex32::new(t.sin() as f32, (t * 0.73).cos() as f32)
            })
            .collect();

        let mut expected_fwd = input32.clone();
        for chunk in expected_fwd.chunks_exact_mut(n) {
            cpu32.forward_in_place(chunk).unwrap();
        }

        let mut buf32 = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
        upload_c32(&input32, &mut buf32);

        let mut graph = MetalFftGraph::with_context(ctx);
        gpu32
            .encode_shared(
                &buf32,
                None,
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut graph,
            )
            .unwrap();
        assert_eq!(graph.pass_count(), 1, "FP32 N={n} must run in 1 SRAM pass");

        // SAFETY: No CPU references to `buf32` exist during GPU execution.
        unsafe { graph.execute_and_clear().unwrap() };

        let got_fwd = download_c32(&buf32, batch * n);
        let err_fwd = rel_err_c32(&got_fwd, &expected_fwd);
        assert!(err_fwd < 1e-5, "FP32 C2C fwd N={n} rel_err={err_fwd:.3e}");

        gpu32
            .encode_shared(
                &buf32,
                None,
                batch,
                Direction::Inverse,
                Normalization::Normalized,
                &mut graph,
            )
            .unwrap();
        assert_eq!(graph.pass_count(), 1);

        // SAFETY: No CPU references to `buf32` exist during GPU execution.
        unsafe { graph.execute_and_clear().unwrap() };

        let got_inv = download_c32(&buf32, batch * n);
        let err_inv = rel_err_c32(&got_inv, &input32);
        assert!(err_inv < 1e-5, "FP32 C2C inv N={n} rel_err={err_inv:.3e}");
    }

    for &n in &[128usize, 256, 512, 1024, 2048] {
        let batch = 3;
        let gpu64 = MetalFftPlan::<f64>::new(n).unwrap();
        let cpu64 = furrier_core::FftPlan::<f64>::new(n).unwrap();

        assert_eq!(gpu64.scratch_bytes(batch), 0, "DS N={n} must use 0 scratch");

        let input64: Vec<Complex64> = (0..batch * n)
            .map(|i| {
                let t = (i as f64) * 0.041 - 0.23;
                Complex64::new(t.sin(), (t * 0.61).cos())
            })
            .collect();

        let mut expected_fwd = input64.clone();
        for chunk in expected_fwd.chunks_exact_mut(n) {
            cpu64.forward_in_place(chunk).unwrap();
        }

        let mut buf64 = ctx.alloc_shared::<[f32; 4]>(batch * n).unwrap();
        upload_c64_ds(&input64, &mut buf64);

        let mut graph = MetalFftGraph::with_context(ctx);
        gpu64
            .encode_shared(
                &buf64,
                None,
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut graph,
            )
            .unwrap();
        assert_eq!(graph.pass_count(), 1, "DS N={n} must run in 1 SRAM pass");

        // SAFETY: No CPU references to `buf64` exist during GPU execution.
        unsafe { graph.execute_and_clear().unwrap() };

        let got_fwd = download_c64_ds(&buf64, batch * n);
        let err_fwd = rel_err_c64(&got_fwd, &expected_fwd);
        assert!(err_fwd < 1e-13, "DS C2C fwd N={n} rel_err={err_fwd:.3e}");

        gpu64
            .encode_shared(
                &buf64,
                None,
                batch,
                Direction::Inverse,
                Normalization::Normalized,
                &mut graph,
            )
            .unwrap();
        assert_eq!(graph.pass_count(), 1);

        // SAFETY: No CPU references to `buf64` exist during GPU execution.
        unsafe { graph.execute_and_clear().unwrap() };

        let got_inv = download_c64_ds(&buf64, batch * n);
        let err_inv = rel_err_c64(&got_inv, &input64);
        assert!(err_inv < 1e-13, "DS C2C inv N={n} rel_err={err_inv:.3e}");
    }

    // --- Fused single-pass SRAM RFFT / IRFFT (FP32 up to N=8192, DS up to N=4096) ---
    for &n in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
        let batch = 2;
        let gpu32 = MetalRfftPlan::<f32>::new(n).unwrap();
        let cpu32 = furrier_core::RfftPlan::<f32>::new(n).unwrap();
        let spec_len = gpu32.spectrum_len();

        assert_eq!(
            gpu32.scratch_bytes(batch),
            0,
            "FP32 RFFT N={n} must use 0 scratch"
        );

        let input32: Vec<f32> = (0..batch * n)
            .map(|i| ((i as f64) * 0.053 + 0.17).sin() as f32)
            .collect();

        let mut expected_spec = vec![Complex32::new(0.0, 0.0); batch * spec_len];
        for (src, dst) in input32
            .chunks_exact(n)
            .zip(expected_spec.chunks_exact_mut(spec_len))
        {
            dst.copy_from_slice(&cpu32.forward(src).unwrap());
        }

        let mut b_in = ctx.alloc_shared::<f32>(batch * n).unwrap();
        let b_spec = ctx.alloc_shared::<[f32; 2]>(batch * spec_len).unwrap();
        let b_out = ctx.alloc_shared::<f32>(batch * n).unwrap();
        b_in.as_mut_slice::<f32>(batch * n)
            .copy_from_slice(&input32);

        let mut graph = MetalFftGraph::with_context(ctx);
        gpu32
            .encode_forward_shared(&b_in, &b_spec, None, batch, &mut graph)
            .unwrap();
        assert_eq!(
            graph.pass_count(),
            1,
            "FP32 RFFT N={n} must be 1 fused pass"
        );

        gpu32
            .encode_inverse_shared(
                &b_spec,
                &b_out,
                None,
                batch,
                Normalization::Normalized,
                &mut graph,
            )
            .unwrap();
        assert_eq!(
            graph.pass_count(),
            2,
            "FP32 RFFT+IRFFT N={n} must be 2 fused passes"
        );

        // SAFETY: No CPU references to GPU buffers exist during execution.
        unsafe { graph.execute_and_clear().unwrap() };

        let got_spec = download_c32(&b_spec, batch * spec_len);
        let got_out = b_out.as_slice::<f32>(batch * n);
        let err_spec = rel_err_c32(&got_spec, &expected_spec);
        let err_rt = rel_err_f32(got_out, &input32);

        assert!(
            err_spec < 1e-5,
            "FP32 RFFT N={n} spec rel_err={err_spec:.3e}"
        );
        assert!(err_rt < 1e-5, "FP32 IRFFT N={n} rt rel_err={err_rt:.3e}");
    }

    for &n in &[32usize, 64, 128, 256, 512, 1024, 2048, 4096] {
        let batch = 2;
        let gpu64 = MetalRfftPlan::<f64>::new(n).unwrap();
        let cpu64 = furrier_core::RfftPlan::<f64>::new(n).unwrap();
        let spec_len = gpu64.spectrum_len();

        assert_eq!(
            gpu64.scratch_bytes(batch),
            0,
            "DS RFFT N={n} must use 0 scratch"
        );

        let input64: Vec<f64> = (0..batch * n)
            .map(|i| ((i as f64) * 0.029 - 0.41).cos())
            .collect();

        let mut expected_spec = vec![Complex64::new(0.0, 0.0); batch * spec_len];
        for (src, dst) in input64
            .chunks_exact(n)
            .zip(expected_spec.chunks_exact_mut(spec_len))
        {
            dst.copy_from_slice(&cpu64.forward(src).unwrap());
        }

        let mut b_in = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
        let b_spec = ctx.alloc_shared::<[f32; 4]>(batch * spec_len).unwrap();
        let b_out = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
        upload_f64_ds(&input64, &mut b_in);

        let mut graph = MetalFftGraph::with_context(ctx);
        gpu64
            .encode_forward_shared(&b_in, &b_spec, None, batch, &mut graph)
            .unwrap();
        assert_eq!(graph.pass_count(), 1, "DS RFFT N={n} must be 1 fused pass");

        gpu64
            .encode_inverse_shared(
                &b_spec,
                &b_out,
                None,
                batch,
                Normalization::Normalized,
                &mut graph,
            )
            .unwrap();
        assert_eq!(
            graph.pass_count(),
            2,
            "DS RFFT+IRFFT N={n} must be 2 fused passes"
        );

        // SAFETY: No CPU references to GPU buffers exist during execution.
        unsafe { graph.execute_and_clear().unwrap() };

        let got_spec = download_c64_ds(&b_spec, batch * spec_len);
        let got_out = download_f64_ds(&b_out, batch * n);
        let err_spec = rel_err_c64(&got_spec, &expected_spec);
        let err_rt = rel_err_f64(&got_out, &input64);

        assert!(
            err_spec < 1e-13,
            "DS RFFT N={n} spec rel_err={err_spec:.3e}"
        );
        assert!(err_rt < 1e-13, "DS IRFFT N={n} rt rel_err={err_rt:.3e}");
    }
}

#[test]
fn graph_transient_aliasing_chains_3d_conv_and_torus_with_reduced_peak_memory() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    // Chain 3D FFT round-trip + RFFT->transient->IRFFT + MetalConvolver + MetalTorusPlan
    // using `GraphScratch::Auto` and graph-managed intermediate `TransientBuffer`s.
    let plan3d = MetalFftPlan3D::<f32>::new(8, 12, 16).unwrap();
    let vol3d = plan3d.len();
    let orig_3d: Vec<Complex32> = (0..vol3d)
        .map(|i| {
            let t = (i as f64) * 0.09 + 0.1;
            Complex32::new(t.sin() as f32, (t * 0.5).cos() as f32)
        })
        .collect();

    let rfft = MetalRfftPlan::<f32>::new(512).unwrap();
    let orig_r: Vec<f32> = (0..512)
        .map(|i| ((i as f64) * 0.11 - 0.3).sin() as f32)
        .collect();

    let kernel = vec![0.25_f32, -0.5, 0.75, 0.1, -0.2];
    let conv_in: Vec<f32> = (0..128).map(|i| ((i as f64) * 0.17).cos() as f32).collect();
    let conv = MetalConvolver::<f32>::new(conv_in.len(), &kernel).unwrap();
    let expected_conv = conv.convolve(&conv_in).unwrap();

    let torus =
        MetalTorusPlan::<f64>::two_tone(1.0e9, 4, 1.1e9, 3, MetalTorusTruncation::Box, 2).unwrap();
    let mut torus_in = vec![Complex64::new(0.0, 0.0); torus.num_tones()];
    torus_in[0] = Complex64::new(1.25, 0.0);
    for (idx, slot) in torus_in.iter_mut().enumerate().skip(1) {
        let a = (idx as f64) * 0.31;
        *slot = Complex64::new(a.cos() * 0.4, a.sin() * 0.25);
    }

    let mut b_3d = ctx.alloc_shared::<[f32; 2]>(vol3d).unwrap();
    let mut b_r_in = ctx.alloc_shared::<f32>(512).unwrap();
    let b_r_out = ctx.alloc_shared::<f32>(512).unwrap();
    let mut b_conv = ctx.alloc_shared::<f32>(conv.nfft()).unwrap();
    let mut b_t_in = ctx.alloc_shared::<[f32; 4]>(torus.num_tones()).unwrap();
    let b_t_out = ctx.alloc_shared::<[f32; 4]>(torus.num_tones()).unwrap();

    upload_c32(&orig_3d, &mut b_3d);
    b_r_in.as_mut_slice::<f32>(512).copy_from_slice(&orig_r);
    {
        let s = b_conv.as_mut_slice::<f32>(conv.nfft());
        s.fill(0.0);
        s[..conv_in.len()].copy_from_slice(&conv_in);
    }
    upload_c64_ds(&torus_in, &mut b_t_in);

    let mut graph = MetalFftGraph::with_context(ctx);

    // Allocate an intermediate spectrum transient that stays live across an intervening 3D FFT
    // so both overlapping and non-overlapping transient intervals are exercised simultaneously.
    let t_rfft_spec = graph
        .alloc_transient(rfft.spectrum_len() * std::mem::size_of::<[f32; 2]>())
        .unwrap();
    let t_torus_time = graph
        .alloc_transient(torus.num_samples() * std::mem::size_of::<[f32; 2]>())
        .unwrap();

    // 1. Produce `t_rfft_spec` (live until step 3).
    rfft.encode_forward_shared(&b_r_in, t_rfft_spec, GraphScratch::Auto, 1, &mut graph)
        .unwrap();

    // 2. Intervening 3D FFT round-trip (uses auto transient scratch while `t_rfft_spec` is live!).
    plan3d
        .encode_shared(
            &b_3d,
            GraphScratch::Auto,
            1,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
    plan3d
        .encode_shared(
            &b_3d,
            GraphScratch::Auto,
            1,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

    // 3. Consume `t_rfft_spec` (now dead after this pass!).
    rfft.encode_inverse_shared(
        t_rfft_spec,
        &b_r_out,
        GraphScratch::Auto,
        1,
        Normalization::Normalized,
        &mut graph,
    )
    .unwrap();

    // 4. Convolution (auto transient scratch aliases dead 3D & RFFT transients!).
    conv.encode_convolve_shared(&b_conv, GraphScratch::Auto, 1, &mut graph)
        .unwrap();

    // 5. Harmonic Balance 2-tone DS torus synthesis -> `t_torus_time` -> analysis (all auto-aliased!).
    torus
        .encode_ifft_shared(&b_t_in, t_torus_time, GraphScratch::Auto, 1, &mut graph)
        .unwrap();
    torus
        .encode_fft_shared(t_torus_time, &b_t_out, GraphScratch::Auto, 1, &mut graph)
        .unwrap();

    let mem_plan = graph.transient_memory_plan();
    assert!(mem_plan.peak_bytes() > 0);
    assert!(
        mem_plan.peak_bytes() < mem_plan.unaliased_bytes(),
        "expected transient aliasing savings: peak={} unaliased={}",
        mem_plan.peak_bytes(),
        mem_plan.unaliased_bytes()
    );
    assert!(mem_plan.savings_bytes() > 0);

    // Verify no two overlapping allocations intersect in arena byte range.
    let allocs = mem_plan.allocations();
    for (i, a) in allocs.iter().enumerate() {
        assert_eq!(a.offset % 256, 0);
        for b in &allocs[i + 1..] {
            let live_overlap = a.first_pass <= b.last_pass && b.first_pass <= a.last_pass;
            if live_overlap {
                let byte_disjoint = (a.offset + a.aligned_bytes <= b.offset)
                    || (b.offset + b.aligned_bytes <= a.offset);
                assert!(
                    byte_disjoint,
                    "overlapping live transients {a:?} and {b:?} must not alias"
                );
            }
        }
    }

    // Calling `execute()` without an arena or workspace must fail cleanly when transients are live.
    let err_no_arena = unsafe { graph.execute() }.unwrap_err();
    assert!(matches!(
        err_no_arena,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));

    // Undersized explicit arena must be rejected cleanly.
    let tiny_arena = ctx.alloc_shared_bytes(256).unwrap();
    let err_small_arena = unsafe { graph.execute_with_arena(&tiny_arena) }.unwrap_err();
    assert!(matches!(
        err_small_arena,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));

    // Cross-graph transient buffer must be rejected cleanly.
    let mut other_graph = MetalFftGraph::with_context(ctx);
    let err_cross = rfft
        .encode_forward_shared(&b_r_in, t_rfft_spec, None, 1, &mut other_graph)
        .unwrap_err();
    assert!(matches!(
        err_cross,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));

    // Execute via MetalWorkspace (allocates one aliased arena of size `peak_bytes()`), verify, and replay!
    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: No CPU references to external buffers exist during GPU execution.
    unsafe { graph.execute_with_workspace(&mut ws).unwrap() };

    let got_3d = download_c32(&b_3d, vol3d);
    let got_r = b_r_out.as_slice::<f32>(512);
    let got_conv = &b_conv.as_slice::<f32>(conv.nfft())[..conv.output_len()];
    let got_torus = download_c64_ds(&b_t_out, torus.num_tones());

    assert!(rel_err_c32(&got_3d, &orig_3d) < 1e-4);
    assert!(rel_err_f32(got_r, &orig_r) < 1e-4);
    assert!(rel_err_f32(got_conv, &expected_conv) < 1e-4);
    assert!(rel_err_c64(&got_torus, &torus_in) < 1e-11);

    // Replay the exact same recorded graph without re-encoding, then clear.
    // SAFETY: No CPU references to external buffers exist during GPU execution.
    unsafe { graph.execute_with_workspace_and_clear(&mut ws).unwrap() };
    assert!(graph.is_empty());
    assert_eq!(graph.peak_transient_bytes(), 0);

    let got_3d_2 = download_c32(&b_3d, vol3d);
    let got_r_2 = b_r_out.as_slice::<f32>(512);
    let got_torus2 = download_c64_ds(&b_t_out, torus.num_tones());

    assert!(rel_err_c32(&got_3d_2, &orig_3d) < 2e-4);
    assert!(rel_err_f32(got_r_2, &orig_r) < 1e-4);
    assert!(rel_err_c64(&got_torus2, &torus_in) < 1e-11);

    // Stale `t_rfft_spec` from before `clear()` must now be rejected cleanly.
    let err_stale = rfft
        .encode_forward_shared(&b_r_in, t_rfft_spec, None, 1, &mut graph)
        .unwrap_err();
    assert!(matches!(
        err_stale,
        MetalFftError::Metal(MetalError::InvalidArgument { .. })
    ));
}

#[test]
fn small_n_batched_kernels_and_fused_torus_scatter_icb_parity() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    // Exercise power-of-two (`<= 64`) and non-power-of-two 7-smooth (`<= 64`) multi-FFT-per-TG
    // kernels across both partial-tail and multi-threadgroup batch counts in f32 and f64 (DS).
    let small_lengths = [
        2usize, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 24, 30, 32, 48, 60, 63, 64,
    ];
    let batches = [1usize, 3, 7, 17, 129, 257];

    for &n in &small_lengths {
        let cpu32 = furrier_core::FftPlan::<f32>::new(n).unwrap();
        let gpu32 = MetalFftPlan::<f32>::new(n).unwrap();
        assert!(gpu32.uses_indirect_command_buffer());

        let cpu64 = furrier_core::FftPlan::<f64>::new(n).unwrap();
        let gpu64 = MetalFftPlan::<f64>::new(n).unwrap();
        assert!(gpu64.uses_indirect_command_buffer());

        let mut ws = MetalWorkspace::with_context(ctx);

        for &batch in &batches {
            let total = batch * n;
            let input32: Vec<Complex32> = (0..total)
                .map(|i| {
                    let x = (i as f64) * 0.17 - 0.3;
                    Complex32::new(x.sin() as f32, (x * 1.3).cos() as f32)
                })
                .collect();

            let mut expected32 = input32.clone();
            for chunk in expected32.chunks_exact_mut(n) {
                cpu32.forward_in_place(chunk).unwrap();
            }

            let mut got32 = input32.clone();
            gpu32
                .process_batch_with(
                    &mut got32,
                    Direction::Forward,
                    Normalization::Unnormalized,
                    &mut ws,
                )
                .unwrap();

            assert!(
                rel_err_c32(&got32, &expected32) < 5e-5,
                "f32 small-N batched forward mismatch for N={n}, batch={batch}"
            );

            gpu32
                .process_batch_with(
                    &mut got32,
                    Direction::Inverse,
                    Normalization::Normalized,
                    &mut ws,
                )
                .unwrap();

            assert!(
                rel_err_c32(&got32, &input32) < 5e-5,
                "f32 small-N batched inverse roundtrip mismatch for N={n}, batch={batch}"
            );

            // Also verify f64 double-single parity for representative batch counts.
            if batch == 1 || batch == 17 || batch == 129 {
                let input64: Vec<Complex64> = (0..total)
                    .map(|i| {
                        let x = (i as f64) * 0.23 + 0.11;
                        Complex64::new(x.sin(), (x * 0.9).cos())
                    })
                    .collect();

                let mut expected64 = input64.clone();
                for chunk in expected64.chunks_exact_mut(n) {
                    cpu64.forward_in_place(chunk).unwrap();
                }

                let mut got64 = input64.clone();
                gpu64
                    .process_batch_with(
                        &mut got64,
                        Direction::Forward,
                        Normalization::Unnormalized,
                        &mut ws,
                    )
                    .unwrap();

                assert!(
                    rel_err_c64(&got64, &expected64) < 1e-11,
                    "ds small-N batched forward mismatch for N={n}, batch={batch}"
                );

                gpu64
                    .process_batch_with(
                        &mut got64,
                        Direction::Inverse,
                        Normalization::Normalized,
                        &mut ws,
                    )
                    .unwrap();

                assert!(
                    rel_err_c64(&got64, &input64) < 1e-11,
                    "ds small-N batched inverse mismatch for N={n}, batch={batch}"
                );
            }
        }
    }

    // Verify fused `torus_scatter_dense` uses 1 pass before RFFT (total 2 passes for 1-tone pow2
    // fused-SRAM RFFT!) and activates hardware ICB on both MetalTorusPlan and PreparedMetalGraph.
    let torus1 = MetalTorusPlan::<f32>::one_tone(1.0e9, 15, 1).unwrap();
    assert_eq!(torus1.num_samples(), 32);
    assert!(torus1.uses_indirect_command_buffer());

    let mut g = MetalFftGraph::with_context(ctx);
    let b_spec = ctx.alloc_shared::<[f32; 2]>(torus1.num_tones()).unwrap();
    let b_real = ctx.alloc_shared::<f32>(torus1.num_samples()).unwrap();
    let b_scr = ctx.alloc_shared_bytes(torus1.scratch_bytes(1)).unwrap();

    torus1
        .encode_ifft_shared(&b_spec, &b_real, &b_scr, 1, &mut g)
        .unwrap();

    // 1-tone s1 = 32 -> fused TgEven IRFFT (1 pass) + fused torus_scatter_dense (1 pass) = 2 passes!
    assert_eq!(
        g.pass_count(),
        2,
        "1-tone pow2 torus IFFT must fuse zero+scatter into 1 pass + 1 fused IRFFT pass"
    );

    let prep = g.prepare().unwrap();
    assert!(prep.uses_indirect_command_buffer());
}
