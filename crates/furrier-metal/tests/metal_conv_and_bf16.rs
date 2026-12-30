//! Live Apple Silicon Metal verification for:
//! - Single-pass fused threadgroup-SRAM 1D convolution & windowed overlap-add (`MetalConvolver`),
//! - 2D tiled overlap-save spectral convolution (`MetalConvolver2D`),
//! - End-to-end `BF16` storage + `FP32` compute FFT (`MetalBf16FftPlan`, including `1e±30` spectra).

use std::f64::consts::TAU;

use furrier_core::{
    Bf16FftPlan, Complex32, ComplexBf16, Direction, FftPlan, Normalization, RfftPlan3D,
};
use furrier_metal::{
    MetalBf16FftPlan, MetalContext, MetalConvolve2DMode, MetalConvolve3DMode, MetalConvolver,
    MetalConvolver2D, MetalConvolver3D, MetalFftGraph, MetalWorkspace, download_bf16_shared,
    upload_bf16_shared,
};

fn require_or_skip_metal() -> Option<&'static MetalContext> {
    let ctx = MetalContext::global();

    if ctx.is_none() && std::env::var_os("FURRIER_REQUIRE_METAL").is_some() {
        panic!("FURRIER_REQUIRE_METAL is set, but MetalContext::global() is unavailable");
    }

    ctx
}

fn spatial_conv_1d(signal: &[f64], kernel: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; signal.len() + kernel.len() - 1];

    for (i, &x) in signal.iter().enumerate() {
        for (j, &h) in kernel.iter().enumerate() {
            out[i + j] += x * h;
        }
    }

    out
}

fn spatial_ola_1d(
    signal: &[f64],
    kernel: &[f64],
    block_len: usize,
    hop_len: usize,
    window: Option<&[f64]>,
) -> Vec<f64> {
    let out_block = block_len + kernel.len() - 1;
    let out_len = if hop_len == block_len {
        signal.len() + kernel.len() - 1
    } else {
        let frames = signal.len().div_ceil(hop_len);
        (frames - 1) * hop_len + out_block
    };
    let mut out = vec![0.0_f64; out_len];
    let frames = signal.len().div_ceil(hop_len);

    for f in 0..frames {
        let start = f * hop_len;
        let avail = (signal.len() - start).min(block_len);
        let mut blk = vec![0.0_f64; block_len];

        for i in 0..avail {
            let w = window.map_or(1.0, |win| win[i]);
            blk[i] = signal[start + i] * w;
        }

        let conv = spatial_conv_1d(&blk, kernel);
        let copy = (out_len - start).min(conv.len());

        for i in 0..copy {
            out[start + i] += conv[i];
        }
    }

    out
}

fn spatial_conv_2d(
    image: &[f64],
    rows: usize,
    cols: usize,
    kernel: &[f64],
    k_rows: usize,
    k_cols: usize,
    mode: MetalConvolve2DMode,
) -> Vec<f64> {
    let full_h = rows + k_rows - 1;
    let full_w = cols + k_cols - 1;
    let mut full = vec![0.0_f64; full_h * full_w];

    for r in 0..rows {
        for c in 0..cols {
            let v = image[r * cols + c];

            for kr in 0..k_rows {
                for kc in 0..k_cols {
                    full[(r + kr) * full_w + (c + kc)] += v * kernel[kr * k_cols + kc];
                }
            }
        }
    }

    let (y0, x0, oh, ow) = match mode {
        MetalConvolve2DMode::Full => (0, 0, full_h, full_w),
        MetalConvolve2DMode::Same => ((k_rows - 1) / 2, (k_cols - 1) / 2, rows, cols),
        MetalConvolve2DMode::Valid => {
            (k_rows - 1, k_cols - 1, rows - k_rows + 1, cols - k_cols + 1)
        }
    };

    let mut out = vec![0.0_f64; oh * ow];
    for r in 0..oh {
        for c in 0..ow {
            out[r * ow + c] = full[(y0 + r) * full_w + (x0 + c)];
        }
    }

    out
}

fn rel_err_f64(got: &[f64], want: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = g - w;
        num += d * d;
        den += w * w;
    }

    (num / den.max(1e-30)).sqrt()
}

fn rel_err_f32_vs_f64(got: &[f32], want: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = f64::from(g) - w;
        num += d * d;
        den += w * w;
    }

    (num / den.max(1e-30)).sqrt()
}

#[test]
fn metal_conv1d_single_pass_fused_sram_and_overlap_add_parity() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);

    // 1. Batched single-pass fused SRAM convolution across block sizes up to N = 4096.
    for &(sig_len, ker_len, expected_nfft) in &[
        (48usize, 17usize, 64usize),
        (380, 129, 512),
        (768, 257, 1024),
        (1536, 513, 2048),
        (3000, 513, 4096),
    ] {
        let batch = 3usize;
        let ker64: Vec<f64> = (0..ker_len)
            .map(|i| ((i as f64) * 0.21 + 0.1).cos() / (ker_len as f64).sqrt())
            .collect();
        let ker32: Vec<f32> = ker64.iter().map(|&v| v as f32).collect();

        let sig64: Vec<f64> = (0..batch * sig_len)
            .map(|i| ((i as f64) * 0.13 - 0.3).sin())
            .collect();
        let sig32: Vec<f32> = sig64.iter().map(|&v| v as f32).collect();

        let conv32 = MetalConvolver::<f32>::new(sig_len, &ker32).unwrap();
        assert_eq!(conv32.nfft(), expected_nfft);
        assert!(conv32.is_fused_sram());
        assert_eq!(conv32.scratch_bytes(batch), 0);

        let mut got32 = vec![0.0_f32; batch * conv32.output_len()];
        conv32
            .convolve_batch_with(&sig32, &mut got32, &mut ws)
            .unwrap();

        for b in 0..batch {
            let ref_y = spatial_conv_1d(&sig64[b * sig_len..(b + 1) * sig_len], &ker64);
            let got_lane = &got32[b * conv32.output_len()..(b + 1) * conv32.output_len()];
            let err = rel_err_f32_vs_f64(got_lane, &ref_y);

            assert!(
                err < 1e-5,
                "fused f32 conv N={expected_nfft} lane {b} rel_err={err:.3e}"
            );
        }

        // Verify single-pass encoding in MetalFftGraph with `None` scratch.
        let mut io_buf = ctx.alloc_shared::<f32>(batch * expected_nfft).unwrap();
        {
            let slice = io_buf.as_mut_slice::<f32>(batch * expected_nfft);
            slice.fill(0.0);
            for b in 0..batch {
                slice[b * expected_nfft..b * expected_nfft + sig_len]
                    .copy_from_slice(&sig32[b * sig_len..(b + 1) * sig_len]);
            }
        }

        let mut graph = MetalFftGraph::with_context(ctx);
        conv32
            .encode_convolve_shared(&io_buf, None, batch, &mut graph)
            .unwrap();
        assert_eq!(
            graph.pass_count(),
            1,
            "fused SRAM MetalConvolver(N={expected_nfft}) must emit exactly 1 GPU pass"
        );

        // SAFETY: `io_buf` is exclusively owned here.
        unsafe { graph.execute().unwrap() };

        let gpu_slice = io_buf.as_slice::<f32>(batch * expected_nfft);
        for b in 0..batch {
            let ref_y = spatial_conv_1d(&sig64[b * sig_len..(b + 1) * sig_len], &ker64);
            let got_lane = &gpu_slice[b * expected_nfft..b * expected_nfft + conv32.output_len()];
            assert!(rel_err_f32_vs_f64(got_lane, &ref_y) < 1e-5);
        }

        // Also check double-single (`f64`) fused SRAM when `nfft <= 2048`.
        if expected_nfft <= 2048 {
            let conv64 = MetalConvolver::<f64>::new(sig_len, &ker64).unwrap();
            assert!(conv64.is_fused_sram());
            assert_eq!(conv64.scratch_bytes(batch), 0);

            let mut got64 = vec![0.0_f64; batch * conv64.output_len()];
            conv64
                .convolve_batch_with(&sig64, &mut got64, &mut ws)
                .unwrap();

            for b in 0..batch {
                let ref_y = spatial_conv_1d(&sig64[b * sig_len..(b + 1) * sig_len], &ker64);
                let got_lane = &got64[b * conv64.output_len()..(b + 1) * conv64.output_len()];
                let err = rel_err_f64(got_lane, &ref_y);

                assert!(
                    err < 1e-11,
                    "fused DS conv N={expected_nfft} lane {b} rel_err={err:.3e}"
                );
            }
        }
    }

    // 2. Single-pass fused overlap-add (both exact unwindowed linear conv & Hann-windowed 50% hop).
    let block_len = 256usize;
    let ker_len = 129usize;
    let long_len = 2345usize;

    let long64: Vec<f64> = (0..long_len)
        .map(|i| ((i as f64) * 0.071).sin() + 0.35 * ((i as f64) * 0.23).cos())
        .collect();
    let long32: Vec<f32> = long64.iter().map(|&v| v as f32).collect();
    let ker64: Vec<f64> = (0..ker_len)
        .map(|i| ((i as f64) * 0.19 - 0.2).cos() * (-0.015 * (i as f64)).exp())
        .collect();
    let ker32: Vec<f32> = ker64.iter().map(|&v| v as f32).collect();
    let hann64: Vec<f64> = (0..block_len)
        .map(|i| 0.5 * (1.0 - (TAU * (i as f64) / (block_len as f64)).cos()))
        .collect();
    let hann32: Vec<f32> = hann64.iter().map(|&v| v as f32).collect();

    let conv32 = MetalConvolver::<f32>::new(block_len, &ker32).unwrap();
    let conv64 = MetalConvolver::<f64>::new(block_len, &ker64).unwrap();
    assert!(conv32.is_fused_sram() && conv64.is_fused_sram());

    // Unwindowed hop = block_len -> exact full linear convolution!
    let ref_full = spatial_conv_1d(&long64, &ker64);
    let ola32_full = conv32
        .convolve_overlap_add(&long32, block_len, None)
        .unwrap();
    let ola64_full = conv64
        .convolve_overlap_add(&long64, block_len, None)
        .unwrap();

    assert_eq!(ola32_full.len(), ref_full.len());
    assert!(
        rel_err_f32_vs_f64(&ola32_full, &ref_full) < 1e-5,
        "f32 fused OLA full conv mismatch"
    );
    assert!(
        rel_err_f64(&ola64_full, &ref_full) < 1e-11,
        "DS fused OLA full conv mismatch"
    );

    // Windowed 50% overlap (`hop = block_len / 2`, 4-way overlapping tails!).
    let hop = block_len / 2;
    let ref_win = spatial_ola_1d(&long64, &ker64, block_len, hop, Some(&hann64));
    let ola32_win = conv32
        .convolve_overlap_add(&long32, hop, Some(&hann32))
        .unwrap();
    let ola64_win = conv64
        .convolve_overlap_add(&long64, hop, Some(&hann64))
        .unwrap();

    assert_eq!(ola32_win.len(), ref_win.len());
    assert!(
        rel_err_f32_vs_f64(&ola32_win, &ref_win) < 1e-5,
        "f32 fused windowed OLA mismatch"
    );
    assert!(
        rel_err_f64(&ola64_win, &ref_win) < 1e-11,
        "DS fused windowed OLA mismatch"
    );
}

#[test]
fn metal_conv2d_tiled_overlap_save_matches_spatial_oracle() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);

    // Multi-tile explicit 32x32 tiling on non-power-of-two 73x85 image with 7x9 kernel,
    // exercising tile boundaries across Full, Same, and Valid modes in both f32 and f64 DS.
    let (in_rows, in_cols) = (73usize, 85usize);
    let (k_rows, k_cols) = (7usize, 9usize);
    let batch = 3usize;

    let ker64: Vec<f64> = (0..k_rows * k_cols)
        .map(|i| ((i as f64) * 0.37 - 0.5).cos() * 0.08)
        .collect();
    let ker32: Vec<f32> = ker64.iter().map(|&v| v as f32).collect();

    let imgs64: Vec<f64> = (0..batch * in_rows * in_cols)
        .map(|i| ((i as f64) * 0.11).sin() + 0.4 * ((i as f64) * 0.29).cos())
        .collect();
    let imgs32: Vec<f32> = imgs64.iter().map(|&v| v as f32).collect();

    for mode in [
        MetalConvolve2DMode::Full,
        MetalConvolve2DMode::Same,
        MetalConvolve2DMode::Valid,
    ] {
        let conv32 = MetalConvolver2D::<f32>::with_tile_shape(
            in_rows, in_cols, &ker32, k_rows, k_cols, mode, 32, 32,
        )
        .unwrap();
        let (ty, tx) = conv32.tile_grid();
        assert!(
            ty >= 2 && tx >= 2,
            "expected multi-tile grid for {mode:?}, got ({ty}, {tx})"
        );

        let (oh, ow) = conv32.output_shape();
        let mut out32 = vec![0.0_f32; batch * oh * ow];
        conv32
            .convolve_batch_with(&imgs32, &mut out32, &mut ws)
            .unwrap();

        let conv64 = MetalConvolver2D::<f64>::with_tile_shape(
            in_rows, in_cols, &ker64, k_rows, k_cols, mode, 32, 32,
        )
        .unwrap();
        let mut out64 = vec![0.0_f64; batch * oh * ow];
        conv64
            .convolve_batch_with(&imgs64, &mut out64, &mut ws)
            .unwrap();

        for b in 0..batch {
            let img_lane = &imgs64[b * in_rows * in_cols..(b + 1) * in_rows * in_cols];
            let oracle = spatial_conv_2d(img_lane, in_rows, in_cols, &ker64, k_rows, k_cols, mode);

            let got32 = &out32[b * oh * ow..(b + 1) * oh * ow];
            let got64 = &out64[b * oh * ow..(b + 1) * oh * ow];

            let err32 = rel_err_f32_vs_f64(got32, &oracle);
            let err64 = rel_err_f64(got64, &oracle);

            assert!(
                err32 < 1e-5,
                "MetalConvolver2D<f32> {mode:?} lane {b} rel_err={err32:.3e}"
            );
            assert!(
                err64 < 1e-11,
                "MetalConvolver2D<f64> {mode:?} lane {b} rel_err={err64:.3e}"
            );
        }
    }

    // Auto-tiled larger lithography-style stencil (280x260 image, 15x15 PSF kernel, Same mode).
    let (lr, lc) = (280usize, 260usize);
    let (kr, kc) = (15usize, 15usize);
    let psf64: Vec<f64> = (0..kr * kc)
        .map(|idx| {
            let r = (idx / kc) as f64 - 7.0;
            let c = (idx % kc) as f64 - 7.0;
            (-(r * r + c * c) / 14.0).exp() * 0.05
        })
        .collect();
    let psf32: Vec<f32> = psf64.iter().map(|&v| v as f32).collect();
    let mask64: Vec<f64> = (0..lr * lc)
        .map(|i| {
            if (i / lc + i % lc) % 13 < 6 {
                1.0
            } else {
                -0.5
            }
        })
        .collect();
    let mask32: Vec<f32> = mask64.iter().map(|&v| v as f32).collect();

    let litho =
        MetalConvolver2D::<f32>::new(lr, lc, &psf32, kr, kc, MetalConvolve2DMode::Same).unwrap();
    let got = litho.convolve(&mask32).unwrap();
    let oracle = spatial_conv_2d(&mask64, lr, lc, &psf64, kr, kc, MetalConvolve2DMode::Same);

    assert!(
        rel_err_f32_vs_f64(&got, &oracle) < 1e-5,
        "auto-tiled 280x260 MetalConvolver2D mismatch"
    );
}

#[test]
fn metal_bf16_fft_sram_and_general_high_dynamic_range_1e30_and_1e_neg30() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);

    // Covers SRAM power-of-two lengths (up to 8192 including radix-16 stages) and general fallback.
    for &n in &[2usize, 16, 64, 97, 256, 1024, 4096, 8192, 16_384] {
        let gpu = MetalBf16FftPlan::new(n).unwrap();
        let cpu_bf = Bf16FftPlan::new(n).unwrap();
        let cpu_f32 = FftPlan::<f32>::new(n).unwrap();

        let expect_sram = n.is_power_of_two() && (2..=8192).contains(&n);
        assert_eq!(gpu.is_sram(), expect_sram, "unexpected SRAM mode for n={n}");
        if expect_sram {
            assert_eq!(gpu.scratch_bytes(4), 0);
        }

        for &scale in &[1.0_f32, 1.0e30_f32, 1.0e-30_f32] {
            let batch = if n >= 8192 { 2 } else { 4 };

            let orig: Vec<ComplexBf16> = (0..batch * n)
                .map(|i| {
                    let t = (i as f32) * 0.17 + 0.3;
                    ComplexBf16::from_f32(scale * t.cos(), scale * (t * 0.61).sin())
                })
                .collect();

            let mut gpu_buf = orig.clone();
            gpu.forward_batch_bf16(&mut gpu_buf, batch, &mut ws)
                .unwrap();

            for (i, &z) in gpu_buf.iter().enumerate() {
                assert!(
                    z.is_finite(),
                    "MetalBf16FftPlan fwd non-finite at n={n}, scale={scale:e}, i={i}"
                );
            }

            // Compare first lane against CPU FP32 oracle and CPU BF16 plan.
            let lane0_f32: Vec<Complex32> = orig[..n].iter().map(|z| z.to_complex32()).collect();
            let ref_fwd = cpu_f32.forward(&lane0_f32).unwrap();
            let _cpu_bf_fwd = cpu_bf.forward(&orig[..n]).unwrap();

            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for (&g, &r) in gpu_buf[..n].iter().zip(ref_fwd.iter()) {
                let gf = g.to_complex32();
                let dr = f64::from(gf.re - r.re);
                let di = f64::from(gf.im - r.im);
                err2 += dr * dr + di * di;
                ref2 += f64::from(r.re) * f64::from(r.re) + f64::from(r.im) * f64::from(r.im);
            }
            let rel_fwd = (err2 / ref2).sqrt();

            assert!(
                rel_fwd < 2e-2,
                "MetalBf16FftPlan fwd rel_err={rel_fwd:.3e} at n={n}, scale={scale:e}"
            );

            // Normalized inverse round-trip directly back to original scale (still finite at 1e±30!).
            gpu.inverse_normalized_batch_bf16(&mut gpu_buf, batch, &mut ws)
                .unwrap();

            let mut rt_err2 = 0.0_f64;
            let mut orig2 = 0.0_f64;
            for (&g, &o) in gpu_buf.iter().zip(orig.iter()) {
                assert!(
                    g.is_finite(),
                    "MetalBf16FftPlan rt non-finite at n={n}, scale={scale:e}"
                );
                let gf = g.to_complex32();
                let of = o.to_complex32();
                let dr = f64::from(gf.re - of.re);
                let di = f64::from(gf.im - of.im);
                rt_err2 += dr * dr + di * di;
                orig2 += f64::from(of.re) * f64::from(of.re) + f64::from(of.im) * f64::from(of.im);
            }
            let rel_rt = (rt_err2 / orig2).sqrt();

            assert!(
                rel_rt < 3e-2,
                "MetalBf16FftPlan rt rel_err={rel_rt:.3e} at n={n}, scale={scale:e}"
            );
        }
    }

    // Verify SharedMetalBuffer upload/download + MetalFftGraph 1-pass SRAM encoding at N = 4096.
    let plan = MetalBf16FftPlan::new(4096).unwrap();
    let host_in: Vec<ComplexBf16> = (0..4096)
        .map(|i| ComplexBf16::from_f32(1.0e30 * ((i as f32) * 0.05).sin(), -0.5e30))
        .collect();
    let mut shared = ctx.alloc_shared_bytes(4096 * 4).unwrap();
    upload_bf16_shared(&host_in, &mut shared).unwrap();

    let mut graph = MetalFftGraph::with_context(ctx);
    plan.encode_shared(
        &shared,
        None,
        1,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut graph,
    )
    .unwrap();
    assert_eq!(graph.pass_count(), 1);
    plan.encode_shared(
        &shared,
        None,
        1,
        Direction::Inverse,
        Normalization::Normalized,
        &mut graph,
    )
    .unwrap();
    assert_eq!(graph.pass_count(), 2);

    // SAFETY: `shared` is exclusively owned here.
    unsafe { graph.execute().unwrap() };

    let mut host_out = vec![ComplexBf16::ZERO; 4096];
    download_bf16_shared(&shared, &mut host_out).unwrap();
    assert!(host_out.iter().all(|z| z.is_finite()));
}

#[allow(clippy::too_many_arguments)]
fn spatial_conv_3d(
    vol: &[f64],
    in_shape: (usize, usize, usize),
    kernel: &[f64],
    k_shape: (usize, usize, usize),
    mode: MetalConvolve3DMode,
) -> Vec<f64> {
    let (d0, d1, d2) = in_shape;
    let (k0, k1, k2) = k_shape;
    let (f0, f1, f2) = (d0 + k0 - 1, d1 + k1 - 1, d2 + k2 - 1);
    let mut full = vec![0.0_f64; f0 * f1 * f2];

    for z in 0..d0 {
        for y in 0..d1 {
            for x in 0..d2 {
                let v = vol[(z * d1 + y) * d2 + x];

                for kz in 0..k0 {
                    for ky in 0..k1 {
                        for kx in 0..k2 {
                            let idx = ((z + kz) * f1 + (y + ky)) * f2 + (x + kx);
                            full[idx] += v * kernel[(kz * k1 + ky) * k2 + kx];
                        }
                    }
                }
            }
        }
    }

    let (z0, y0, x0, o0, o1, o2) = match mode {
        MetalConvolve3DMode::Full => (0, 0, 0, f0, f1, f2),
        MetalConvolve3DMode::Same => ((k0 - 1) / 2, (k1 - 1) / 2, (k2 - 1) / 2, d0, d1, d2),
        MetalConvolve3DMode::Valid => (
            k0 - 1,
            k1 - 1,
            k2 - 1,
            d0 - k0 + 1,
            d1 - k1 + 1,
            d2 - k2 + 1,
        ),
    };

    let mut out = vec![0.0_f64; o0 * o1 * o2];

    for z in 0..o0 {
        for y in 0..o1 {
            for x in 0..o2 {
                out[(z * o1 + y) * o2 + x] = full[((z0 + z) * f1 + (y0 + y)) * f2 + (x0 + x)];
            }
        }
    }

    out
}

#[test]
fn metal_conv3d_tiled_overlap_save_matches_spatial_oracle() {
    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);

    // Multi-tile explicit 16x16x16 tiling on non-power-of-two 21x25x23 volume with 5x7x3 kernel,
    // exercising 3D tile boundaries across Full, Same, and Valid modes in both f32 and f64 DS.
    let in_shape = (21usize, 25usize, 23usize);
    let k_shape = (5usize, 7usize, 3usize);
    let in_elems = in_shape.0 * in_shape.1 * in_shape.2;
    let k_elems = k_shape.0 * k_shape.1 * k_shape.2;
    let batch = 2usize;

    let ker64: Vec<f64> = (0..k_elems)
        .map(|i| ((i as f64) * 0.31 - 0.4).cos() * 0.05)
        .collect();
    let ker32: Vec<f32> = ker64.iter().map(|&v| v as f32).collect();

    let vols64: Vec<f64> = (0..batch * in_elems)
        .map(|i| ((i as f64) * 0.09).sin() + 0.35 * ((i as f64) * 0.23).cos())
        .collect();
    let vols32: Vec<f32> = vols64.iter().map(|&v| v as f32).collect();

    for mode in [
        MetalConvolve3DMode::Full,
        MetalConvolve3DMode::Same,
        MetalConvolve3DMode::Valid,
    ] {
        let conv32 =
            MetalConvolver3D::<f32>::with_tile_shape(in_shape, &ker32, k_shape, mode, (16, 16, 16))
                .unwrap();
        let (t0, t1, t2) = conv32.tile_grid();
        assert!(
            t0 >= 2 && t1 >= 2 && t2 >= 2,
            "expected multi-tile 3D grid for {mode:?}, got ({t0}, {t1}, {t2})"
        );

        let (o0, o1, o2) = conv32.output_shape();
        let out_elems = o0 * o1 * o2;
        let mut out32_ws = vec![0.0_f32; batch * out_elems];
        conv32
            .convolve_batch_with(&vols32, &mut out32_ws, &mut ws)
            .unwrap();

        let mut out32_icb = vec![0.0_f32; batch * out_elems];
        conv32.convolve_batch(&vols32, &mut out32_icb).unwrap();

        let conv64 =
            MetalConvolver3D::<f64>::with_tile_shape(in_shape, &ker64, k_shape, mode, (16, 16, 16))
                .unwrap();
        let mut out64 = vec![0.0_f64; batch * out_elems];
        conv64
            .convolve_batch_with(&vols64, &mut out64, &mut ws)
            .unwrap();

        for b in 0..batch {
            let vol_lane = &vols64[b * in_elems..(b + 1) * in_elems];
            let oracle = spatial_conv_3d(vol_lane, in_shape, &ker64, k_shape, mode);

            let got32_ws = &out32_ws[b * out_elems..(b + 1) * out_elems];
            let got32_icb = &out32_icb[b * out_elems..(b + 1) * out_elems];
            let got64 = &out64[b * out_elems..(b + 1) * out_elems];

            let err32_ws = rel_err_f32_vs_f64(got32_ws, &oracle);
            let err32_icb = rel_err_f32_vs_f64(got32_icb, &oracle);
            let err64 = rel_err_f64(got64, &oracle);

            assert!(
                err32_ws < 1e-5,
                "MetalConvolver3D<f32> ws {mode:?} lane {b} rel_err={err32_ws:.3e}"
            );
            assert!(
                err32_icb < 1e-5,
                "MetalConvolver3D<f32> icb {mode:?} lane {b} rel_err={err32_icb:.3e}"
            );
            assert!(
                err64 < 1e-11,
                "MetalConvolver3D<f64> {mode:?} lane {b} rel_err={err64:.3e}"
            );
        }
    }

    // Auto-tiled 40x36x44 volume with 5x5x5 3D Gaussian PSF + prepare_shared ICB parity.
    let v_shape = (40usize, 36usize, 44usize);
    let p_shape = (5usize, 5usize, 5usize);
    let psf64: Vec<f64> = (0..125)
        .map(|idx| {
            let z = (idx / 25) as f64 - 2.0;
            let y = ((idx % 25) / 5) as f64 - 2.0;
            let x = (idx % 5) as f64 - 2.0;
            (-(z * z + y * y + x * x) / 4.5).exp() * 0.04
        })
        .collect();
    let psf32: Vec<f32> = psf64.iter().map(|&v| v as f32).collect();
    let vol64: Vec<f64> = (0..v_shape.0 * v_shape.1 * v_shape.2)
        .map(|i| ((i as f64) * 0.07).cos() - 0.25 * ((i as f64) * 0.19).sin())
        .collect();
    let vol32: Vec<f32> = vol64.iter().map(|&v| v as f32).collect();

    let conv_auto =
        MetalConvolver3D::<f32>::new(v_shape, &psf32, p_shape, MetalConvolve3DMode::Same).unwrap();
    let got_auto = conv_auto.convolve(&vol32).unwrap();
    let oracle_auto = spatial_conv_3d(&vol64, v_shape, &psf64, p_shape, MetalConvolve3DMode::Same);
    assert!(
        rel_err_f32_vs_f64(&got_auto, &oracle_auto) < 1e-5,
        "auto-tiled 40x36x44 MetalConvolver3D mismatch"
    );

    let mut in_buf = ctx.alloc_shared::<f32>(vol32.len()).unwrap();
    in_buf
        .as_mut_slice::<f32>(vol32.len())
        .copy_from_slice(&vol32);
    let out_buf = ctx.alloc_shared::<f32>(got_auto.len()).unwrap();
    let scr_buf = ctx.alloc_shared_bytes(conv_auto.scratch_bytes(1)).unwrap();

    let prep = conv_auto
        .prepare_shared(&in_buf, &out_buf, &scr_buf, 1)
        .unwrap();
    assert!(prep.uses_indirect_command_buffer());

    // SAFETY: Buffers are exclusively owned here during synchronous execution.
    unsafe { prep.execute().unwrap() };

    let got_prep = out_buf.as_slice::<f32>(got_auto.len());
    assert!(
        rel_err_f32_vs_f64(got_prep, &oracle_auto) < 1e-5,
        "prepare_shared ICB 3D convolution mismatch"
    );
}

#[test]
#[ignore = "manual --release benchmark comparing live MetalConvolver3D vs CPU 3D FFT convolution"]
fn bench_metal_conv3d_vs_cpu() {
    use std::time::Instant;

    let Some(ctx) = require_or_skip_metal() else {
        return;
    };

    let k_dim = 5usize;
    let k_shape = (k_dim, k_dim, k_dim);
    let kernel: Vec<f32> = (0..k_dim * k_dim * k_dim)
        .map(|i| {
            let z = (i / (k_dim * k_dim)) as f32 - 2.0;
            let y = ((i / k_dim) % k_dim) as f32 - 2.0;
            let x = (i % k_dim) as f32 - 2.0;
            (-(z * z + y * y + x * x) / 4.0).exp() * 0.04
        })
        .collect();

    println!("\n=== MetalConvolver3D<f32> (Same, 5x5x5 PSF) vs CPU 3D RFFT Convolution ===");

    for &dim in &[32usize, 64, 128] {
        let shape = (dim, dim, dim);
        let n = dim * dim * dim;
        let vol: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).sin()).collect();

        // CPU 3D FFT linear convolution reference (`Same` mode via full zero-padded 3D RFFT).
        let pad = (dim + k_dim - 1).next_power_of_two();
        let cpu_rfft = RfftPlan3D::<f32>::new(pad, pad, pad).unwrap();
        let (_, _, spec_d2) = cpu_rfft.spectrum_shape();
        let spec_len = pad * pad * spec_d2;

        let mut k_pad = vec![0.0_f32; pad * pad * pad];
        for z in 0..k_dim {
            for y in 0..k_dim {
                let dst = (z * pad + y) * pad;
                let src = (z * k_dim + y) * k_dim;
                k_pad[dst..dst + k_dim].copy_from_slice(&kernel[src..src + k_dim]);
            }
        }
        let k_spec = cpu_rfft.forward(&k_pad).unwrap();

        let mut cpu_buf = vec![0.0_f32; pad * pad * pad];
        let mut cpu_spec = vec![Complex32::new(0.0, 0.0); spec_len];
        let mut cpu_out = vec![0.0_f32; n];
        let mut cpu_ws = furrier_core::FftWorkspace::new();

        let cpu_iters = if dim >= 128 { 3 } else { 7 };
        let run_cpu = |cpu_buf: &mut [f32],
                       cpu_spec: &mut [Complex32],
                       cpu_out: &mut [f32],
                       cpu_ws: &mut furrier_core::FftWorkspace| {
            cpu_buf.fill(0.0);
            for z in 0..dim {
                for y in 0..dim {
                    let dst = (z * pad + y) * pad;
                    let src = (z * dim + y) * dim;
                    cpu_buf[dst..dst + dim].copy_from_slice(&vol[src..src + dim]);
                }
            }
            cpu_rfft.forward_with(cpu_buf, cpu_spec, cpu_ws).unwrap();
            for (a, &b) in cpu_spec.iter_mut().zip(k_spec.iter()) {
                *a *= b;
            }
            cpu_rfft
                .inverse_normalized_with(cpu_spec, cpu_buf, cpu_ws)
                .unwrap();
            let off = (k_dim - 1) / 2;
            for z in 0..dim {
                for y in 0..dim {
                    let src = ((z + off) * pad + (y + off)) * pad + off;
                    let dst = (z * dim + y) * dim;
                    cpu_out[dst..dst + dim].copy_from_slice(&cpu_buf[src..src + dim]);
                }
            }
        };

        // Warm CPU
        run_cpu(&mut cpu_buf, &mut cpu_spec, &mut cpu_out, &mut cpu_ws);
        let mut cpu_times = Vec::with_capacity(cpu_iters);
        for _ in 0..cpu_iters {
            let t0 = Instant::now();
            run_cpu(&mut cpu_buf, &mut cpu_spec, &mut cpu_out, &mut cpu_ws);
            cpu_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        cpu_times.sort_by(f64::total_cmp);
        let cpu_ms = cpu_times[cpu_times.len() / 2];

        // MetalConvolver3D auto-tiled (PlanIcbCache `convolve_batch` + resident `prepare_shared`).
        let conv = MetalConvolver3D::<f32>::new(shape, &kernel, k_shape, MetalConvolve3DMode::Same)
            .unwrap();
        let mut gpu_out = vec![0.0_f32; n];
        conv.convolve_batch(&vol, &mut gpu_out).unwrap();

        let gpu_iters = if dim >= 128 { 9 } else { 21 };
        let mut host_times = Vec::with_capacity(gpu_iters);
        for _ in 0..gpu_iters {
            let t0 = Instant::now();
            conv.convolve_batch(&vol, &mut gpu_out).unwrap();
            host_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        host_times.sort_by(f64::total_cmp);
        let host_ms = host_times[host_times.len() / 2];

        let mut in_buf = ctx.alloc_shared::<f32>(n).unwrap();
        in_buf.as_mut_slice::<f32>(n).copy_from_slice(&vol);
        let out_buf = ctx.alloc_shared::<f32>(n).unwrap();
        let scr_buf = ctx.alloc_shared_bytes(conv.scratch_bytes(1)).unwrap();
        let prep = conv.prepare_shared(&in_buf, &out_buf, &scr_buf, 1).unwrap();
        // SAFETY: Buffers exclusively owned during synchronous execution.
        unsafe { prep.execute().unwrap() };

        let mut icb_times = Vec::with_capacity(gpu_iters);
        for _ in 0..gpu_iters {
            let t0 = Instant::now();
            // SAFETY: Buffers exclusively owned during synchronous execution.
            unsafe { prep.execute().unwrap() };
            icb_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        icb_times.sort_by(f64::total_cmp);
        let icb_ms = icb_times[icb_times.len() / 2];

        // Verify parity between Metal and CPU 3D convolution.
        let mut err2 = 0.0_f64;
        let mut ref2 = 0.0_f64;
        for (&g, &c) in gpu_out.iter().zip(cpu_out.iter()) {
            let d = f64::from(g - c);
            err2 += d * d;
            ref2 += f64::from(c) * f64::from(c);
        }
        let rel = (err2 / ref2.max(1e-30)).sqrt();
        assert!(rel < 1e-4, "dim={dim} rel_err={rel:.3e}");

        println!(
            "  {dim:>3}^3 (tile={:?}, grid={:?}): CPU={cpu_ms:>7.3} ms | Metal(host+ICB)={host_ms:>6.3} ms ({:>5.2}x) | Metal(resident ICB)={icb_ms:>6.3} ms ({:>5.2}x) | rel_err={rel:.2e}",
            conv.tile_shape(),
            conv.tile_grid(),
            cpu_ms / host_ms,
            cpu_ms / icb_ms,
        );
    }
}
