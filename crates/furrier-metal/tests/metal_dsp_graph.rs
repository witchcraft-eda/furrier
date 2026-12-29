//! FR30 Metal GPU DSP tests:
//! - 100% GPU-resident 1D NUFFT (on-device folding, histogram, Blelloch scan, scatter) & batched
//!   multi-channel Type-1 / Type-2 parity (`f32` `< 1e-5`, `f64` DS `< 1e-11`), including multi-block
//!   scan (`num_bins > 1024`).
//! - `MetalCztPlan<f32>` & `MetalCztPlan<f64>` general spiral & Zoom-FFT parity vs CPU `CztPlan`.
//! - `MetalChannelizer<f32>` & `MetalChannelizer<f64>` complex/real DDC (frame-major & channel-major)
//!   and DUC synthesis parity vs exact CPU polyphase filterbank.
//! - End-to-end single-command-buffer fused `MetalFftGraph` chaining
//!   `channelize -> zoom/NUFFT -> complex_to_real -> Welch/STFT/Convolver` with `0` mid-pipeline host syncs.

use std::f64::consts::{PI, TAU};

use furrier_core::{Complex32, Complex64, CztPlan, Direction, FftPlan, NufftOptions, NufftPlan1D};
use furrier_metal::{
    GraphScratch, MetalChannelizer, MetalContext, MetalConvolver, MetalCztPlan, MetalFftGraph,
    MetalNufftPlan1D, MetalStftPlan, MetalWelchPlan, MetalWorkspace, download_complex_shared,
    download_real_shared, upload_complex_shared, upload_real_shared,
};

fn require_metal() -> Option<&'static MetalContext> {
    if let Some(ctx) = MetalContext::global() {
        return Some(ctx);
    }

    if std::env::var_os("FURRIER_REQUIRE_METAL").is_some() {
        panic!("FURRIER_REQUIRE_METAL is set, but MetalContext::global() returned None");
    }

    None
}

fn rel_l2_c64(got: &[Complex64], want: &[Complex64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&a, &b) in got.iter().zip(want.iter()) {
        let d = a - b;
        num += d.norm_sqr();
        den += b.norm_sqr();
    }

    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_c32(got: &[Complex32], want: &[Complex64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&a, &b) in got.iter().zip(want.iter()) {
        let dr = f64::from(a.re) - b.re;
        let di = f64::from(a.im) - b.im;
        num += dr * dr + di * di;
        den += b.norm_sqr();
    }

    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_f64(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&a, &b) in got.iter().zip(want.iter()) {
        let d = a - b;
        num += d * d;
        den += b * b;
    }

    (num / den.max(1e-30)).sqrt()
}

fn rel_l2_f32(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&a, &b) in got.iter().zip(want.iter()) {
        let d = f64::from(a) - f64::from(b);
        num += d * d;
        den += f64::from(b) * f64::from(b);
    }

    (num / den.max(1e-30)).sqrt()
}

fn exact_nufft1d_type1(
    x: &[f64],
    c: &[Complex64],
    n_modes: usize,
    dir: Direction,
) -> Vec<Complex64> {
    let half = (n_modes / 2) as isize;
    let sign = if dir == Direction::Forward { -1.0 } else { 1.0 };
    let mut out = vec![Complex64::new(0.0, 0.0); n_modes];

    for (idx, slot) in out.iter_mut().enumerate() {
        let k = ((idx as isize) - half) as f64;
        let mut acc = Complex64::new(0.0, 0.0);

        for (&xj, &cj) in x.iter().zip(c.iter()) {
            let (s, cs) = (sign * k * xj).sin_cos();
            acc += cj * Complex64::new(cs, s);
        }

        *slot = acc;
    }

    out
}

fn exact_nufft1d_type2(x: &[f64], modes: &[Complex64], dir: Direction) -> Vec<Complex64> {
    let n_modes = modes.len();
    let half = (n_modes / 2) as isize;
    let sign = if dir == Direction::Forward { -1.0 } else { 1.0 };
    let mut out = vec![Complex64::new(0.0, 0.0); x.len()];

    for (&xj, slot) in x.iter().zip(out.iter_mut()) {
        let mut acc = Complex64::new(0.0, 0.0);

        for (idx, &fk) in modes.iter().enumerate() {
            let k = ((idx as isize) - half) as f64;
            let (s, cs) = (sign * k * xj).sin_cos();
            acc += fk * Complex64::new(cs, s);
        }

        *slot = acc;
    }

    out
}

#[test]
fn metal_nufft1d_gpu_resident_and_batched_parity() {
    let Some(ctx) = require_metal() else {
        return;
    };

    // 1. Multi-channel batched Type-1 & Type-2 with wrapped negative/large coordinates across
    //    both `f32` (`< 1e-5`) and `f64` DS (`< 1e-11`), including B = 1, 4, 13 (non-multiple of 8/4).
    let n_modes = 128usize;
    let n_pts = 300usize;
    let x64: Vec<f64> = (0..n_pts)
        .map(|j| {
            // Deliberately span outside [-pi, pi] to test GPU coordinate folding.
            let t = (j as f64) * 0.371_923;
            (t.sin() * 9.5) - 3.2 * (t * 0.43).cos()
        })
        .collect();
    let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
    let x32_as_f64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

    let plan32 = MetalNufftPlan1D::<f32>::new(n_modes, NufftOptions::new(1e-6)).unwrap();
    let plan64 = MetalNufftPlan1D::<f64>::new(n_modes, NufftOptions::new(1e-12)).unwrap();
    let mut ws = MetalWorkspace::with_context(ctx);

    for &batch in &[1usize, 4, 13] {
        let c64: Vec<Complex64> = (0..batch * n_pts)
            .map(|i| {
                Complex64::new(
                    ((i as f64) * 0.13 + 0.2).cos(),
                    ((i as f64) * 0.29 - 0.1).sin(),
                )
            })
            .collect();
        let c32: Vec<Complex32> = c64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();

        for dir in [Direction::Forward, Direction::Inverse] {
            let mut ref_t1 = Vec::with_capacity(batch * n_modes);
            let mut ref_t2 = Vec::with_capacity(batch * n_pts);
            let mut ref_t1_32_exact = Vec::with_capacity(batch * n_modes);
            let mut ref_t2_32_exact = Vec::with_capacity(batch * n_pts);

            for b in 0..batch {
                let m = exact_nufft1d_type1(&x64, &c64[b * n_pts..(b + 1) * n_pts], n_modes, dir);
                let e = exact_nufft1d_type2(&x64, &m, dir);
                ref_t1.extend_from_slice(&m);
                ref_t2.extend_from_slice(&e);

                let c32_f64: Vec<Complex64> = c32[b * n_pts..(b + 1) * n_pts]
                    .iter()
                    .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
                    .collect();
                let m32 = exact_nufft1d_type1(&x32_as_f64, &c32_f64, n_modes, dir);
                let e32 = exact_nufft1d_type2(&x32_as_f64, &m32, dir);
                ref_t1_32_exact.extend_from_slice(&m32);
                ref_t2_32_exact.extend_from_slice(&e32);
            }

            // Host batched APIs (using 100% GPU-resident folding/histogram/scan/scatter)
            let got_t1_64 = plan64.type1_batched(&x64, &c64, batch, dir).unwrap();
            let err_t1_64 = rel_l2_c64(&got_t1_64, &ref_t1);
            assert!(
                err_t1_64 < 1e-11,
                "GPU-resident batched Type-1 f64 DS batch={batch} dir={dir:?}: err={err_t1_64:.3e}"
            );

            let got_t2_64 = plan64.type2_batched(&x64, &ref_t1, batch, dir).unwrap();
            let err_t2_64 = rel_l2_c64(&got_t2_64, &ref_t2);
            assert!(
                err_t2_64 < 1e-11,
                "GPU-resident batched Type-2 f64 DS batch={batch} dir={dir:?}: err={err_t2_64:.3e}"
            );

            let got_t1_32 = plan32.type1_batched(&x32, &c32, batch, dir).unwrap();
            let err_t1_32 = rel_l2_c32(&got_t1_32, &ref_t1_32_exact);
            assert!(
                err_t1_32 < 1e-5,
                "GPU-resident batched Type-1 f32 batch={batch} dir={dir:?}: err={err_t1_32:.3e}"
            );

            let ref_t1_32: Vec<Complex32> = ref_t1_32_exact
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            let got_t2_32 = plan32.type2_batched(&x32, &ref_t1_32, batch, dir).unwrap();
            let err_t2_32 = rel_l2_c32(&got_t2_32, &ref_t2_32_exact);
            assert!(
                err_t2_32 < 1e-5,
                "GPU-resident batched Type-2 f32 batch={batch} dir={dir:?}: err={err_t2_32:.3e}"
            );

            // Device-resident zero-host-roundtrip `execute_type1_batched_shared` / `execute_type2_batched_shared`
            let mut x_buf = ctx.alloc_shared_bytes(n_pts * 8).unwrap();
            let mut c_buf = ctx.alloc_shared_bytes(batch * n_pts * 16).unwrap();
            let mut m_buf = ctx.alloc_shared_bytes(batch * n_modes * 16).unwrap();
            let mut e_buf = ctx.alloc_shared_bytes(batch * n_pts * 16).unwrap();
            upload_real_shared(&x64, &mut x_buf).unwrap();
            upload_complex_shared(&c64, &mut c_buf).unwrap();

            plan64
                .execute_type1_batched_shared(
                    &x_buf, &c_buf, &mut m_buf, n_pts, batch, dir, &mut ws,
                )
                .unwrap();
            plan64
                .execute_type2_batched_shared(
                    &x_buf, &m_buf, &mut e_buf, n_pts, batch, dir, &mut ws,
                )
                .unwrap();

            let mut dev_m = vec![Complex64::new(0.0, 0.0); batch * n_modes];
            let mut dev_e = vec![Complex64::new(0.0, 0.0); batch * n_pts];
            download_complex_shared(&m_buf, &mut dev_m).unwrap();
            download_complex_shared(&e_buf, &mut dev_e).unwrap();

            assert!(rel_l2_c64(&dev_m, &ref_t1) < 1e-11);
            assert!(rel_l2_c64(&dev_e, &ref_t2) < 1e-11);
        }
    }

    // 2. Large multi-block Blelloch scan test (`num_bins > 1024`):
    //    `n_modes = 10_000` -> `grid_len >= 20_000`, `bin_size = 16` -> `num_bins > 1250`!
    let big_modes = 10_000usize;
    let big_pts = 4096usize;
    let big_x: Vec<f64> = (0..big_pts)
        .map(|j| -PI + TAU * ((j as f64) * 0.618_033_988_75).fract())
        .collect();
    let big_c: Vec<Complex64> = (0..big_pts)
        .map(|j| Complex64::new(((j as f64) * 0.09).sin(), ((j as f64) * 0.17).cos()))
        .collect();

    let cpu_big = NufftPlan1D::<f64>::new(big_modes, NufftOptions::new(1e-12)).unwrap();
    let ref_big = cpu_big.type1(&big_x, &big_c, Direction::Forward).unwrap();

    let gpu_big = MetalNufftPlan1D::<f64>::new(big_modes, NufftOptions::new(1e-12)).unwrap();
    let got_big = gpu_big.type1(&big_x, &big_c, Direction::Forward).unwrap();
    let err_big = rel_l2_c64(&got_big, &ref_big);
    assert!(
        err_big < 5e-11,
        "Multi-block GPU Blelloch scan Type-1 f64 DS (M={big_modes}): err={err_big:.3e}"
    );
}

#[test]
fn metal_czt_and_zoom_fft_parity() {
    let Some(_ctx) = require_metal() else {
        return;
    };

    let n = 197usize; // prime input length
    let m = 83usize; // prime output length
    let batch = 6usize;

    let in64: Vec<Complex64> = (0..batch * n)
        .map(|i| {
            Complex64::new(
                ((i as f64) * 0.13).sin() + 0.4 * ((i as f64) * 0.27).cos(),
                ((i as f64) * 0.19).cos(),
            )
        })
        .collect();
    let in32: Vec<Complex32> = in64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let real64: Vec<f64> = in64.iter().map(|z| z.re).collect();
    let real32: Vec<f32> = real64.iter().map(|&v| v as f32).collect();

    // 1. General non-unit-circle decaying spiral CZT (well-conditioned chirp dynamic range)
    let w64 = Complex64::new(0.9999 * (0.04_f64).cos(), -0.9999 * (0.04_f64).sin());
    let a64 = Complex64::new(1.0005 * (0.3_f64).cos(), 1.0005 * (0.3_f64).sin());
    let w32 = Complex32::new(w64.re as f32, w64.im as f32);
    let a32 = Complex32::new(a64.re as f32, a64.im as f32);

    let cpu_czt = CztPlan::<f64>::new(n, m, w64, a64).unwrap();
    let cpu_czt32_ref = CztPlan::<f64>::new(
        n,
        m,
        Complex64::new(f64::from(w32.re), f64::from(w32.im)),
        Complex64::new(f64::from(a32.re), f64::from(a32.im)),
    )
    .unwrap();
    let mut ref_c = Vec::with_capacity(batch * m);
    let mut ref_r = Vec::with_capacity(batch * m);
    let mut ref_c32 = Vec::with_capacity(batch * m);
    let mut ref_r32 = Vec::with_capacity(batch * m);
    for b in 0..batch {
        ref_c.extend(cpu_czt.process(&in64[b * n..(b + 1) * n]).unwrap());
        ref_r.extend(cpu_czt.process_real(&real64[b * n..(b + 1) * n]).unwrap());
        ref_c32.extend(cpu_czt32_ref.process(&in64[b * n..(b + 1) * n]).unwrap());
        ref_r32.extend(
            cpu_czt32_ref
                .process_real(&real64[b * n..(b + 1) * n])
                .unwrap(),
        );
    }

    let gpu_czt64 = MetalCztPlan::<f64>::new(n, m, w64, a64).unwrap();
    let gpu_czt32 = MetalCztPlan::<f32>::new(n, m, w32, a32).unwrap();
    let mut ws = MetalWorkspace::with_context(gpu_czt64.context());

    let mut out64_c = vec![Complex64::new(0.0, 0.0); batch * m];
    let mut out64_r = vec![Complex64::new(0.0, 0.0); batch * m];
    let mut out32_c = vec![Complex32::new(0.0, 0.0); batch * m];
    let mut out32_r = vec![Complex32::new(0.0, 0.0); batch * m];

    gpu_czt64
        .process_batch_with(&in64, &mut out64_c, &mut ws)
        .unwrap();
    gpu_czt64
        .process_real_batch_with(&real64, &mut out64_r, &mut ws)
        .unwrap();
    gpu_czt32
        .process_batch_with(&in32, &mut out32_c, &mut ws)
        .unwrap();
    gpu_czt32
        .process_real_batch_with(&real32, &mut out32_r, &mut ws)
        .unwrap();

    let e64_c = rel_l2_c64(&out64_c, &ref_c);
    let e64_r = rel_l2_c64(&out64_r, &ref_r);
    let e32_c = rel_l2_c32(&out32_c, &ref_c32);
    let e32_r = rel_l2_c32(&out32_r, &ref_r32);
    assert!(e64_c < 1e-11, "MetalCztPlan<f64> complex err={e64_c:.3e}");
    assert!(e64_r < 1e-11, "MetalCztPlan<f64> real err={e64_r:.3e}");
    assert!(e32_c < 1e-5, "MetalCztPlan<f32> complex err={e32_c:.3e}");
    assert!(e32_r < 1e-5, "MetalCztPlan<f32> real err={e32_r:.3e}");

    // 2. Unit-circle Zoom-FFT (`zoom_fft` & `zoom_fft_hz`, endpoint true/false)
    for &endpoint in &[true, false] {
        let cpu_z = CztPlan::<f64>::zoom_fft_hz(n, m, 120.0, 185.0, 1000.0, endpoint).unwrap();
        let ref_z = cpu_z.process_real(&real64[..n]).unwrap();

        let gpu_z64 =
            MetalCztPlan::<f64>::zoom_fft_hz(n, m, 120.0, 185.0, 1000.0, endpoint).unwrap();
        let got_z64 = gpu_z64.process_real(&real64[..n]).unwrap();
        assert!(rel_l2_c64(&got_z64, &ref_z) < 1e-11);

        let gpu_z32 =
            MetalCztPlan::<f32>::zoom_fft_hz(n, m, 120.0, 185.0, 1000.0, endpoint).unwrap();
        let got_z32 = gpu_z32.process_real(&real32[..n]).unwrap();
        assert!(rel_l2_c32(&got_z32, &ref_z) < 1e-5);
    }
}

#[test]
fn metal_channelizer_ddc_duc_parity() {
    let Some(_ctx) = require_metal() else {
        return;
    };

    let m_ch = 8usize;
    let p_taps = 12usize;
    let num_frames = 48usize;
    let total = num_frames * m_ch;

    // Simple known prototype filter so we can compute exact CPU reference without furrier-spectral.
    let proto64: Vec<f64> = (0..m_ch * p_taps)
        .map(|i| {
            let x = (i as f64) - 0.5 * ((m_ch * p_taps - 1) as f64);
            let sinc = if x.abs() < 1e-12 {
                1.0 / (m_ch as f64)
            } else {
                (PI * x / (m_ch as f64)).sin() / (PI * x)
            };
            let w = 0.54 - 0.46 * (TAU * (i as f64) / ((m_ch * p_taps - 1) as f64)).cos();
            sinc * w
        })
        .collect();
    let proto32: Vec<f32> = proto64.iter().map(|&v| v as f32).collect();

    let sig64: Vec<Complex64> = (0..total)
        .map(|i| {
            // Tone centered in channel 3 (+3/8 cycles/sample) + channel 1
            let ph3 = TAU * 3.0 * (i as f64) / (m_ch as f64);
            let ph1 = TAU * 1.0 * (i as f64) / (m_ch as f64);
            Complex64::new(ph3.cos() + 0.4 * ph1.cos(), ph3.sin() + 0.4 * ph1.sin())
        })
        .collect();
    let sig32: Vec<Complex32> = sig64
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let rsig64: Vec<f64> = sig64.iter().map(|z| z.re).collect();
    let rsig32: Vec<f32> = rsig64.iter().map(|&v| v as f32).collect();

    // Exact CPU reference analysis & synthesis
    let cpu_fft = FftPlan::<f64>::new(m_ch).unwrap();
    let mut ref_ddc = vec![Complex64::new(0.0, 0.0); total];
    let mut ref_ddc_real = vec![Complex64::new(0.0, 0.0); total];
    for f in 0..num_frames {
        let max_tap = (f + 1).min(p_taps);
        for m in 0..m_ch {
            let rev_m = m_ch - 1 - m;
            let mut acc_c = Complex64::new(0.0, 0.0);
            let mut acc_r = 0.0_f64;
            for tap in 0..max_tap {
                let h = proto64[m + tap * m_ch];
                acc_c += sig64[(f - tap) * m_ch + rev_m] * h;
                acc_r += rsig64[(f - tap) * m_ch + rev_m] * h;
            }
            ref_ddc[f * m_ch + m] = acc_c;
            ref_ddc_real[f * m_ch + m] = Complex64::new(acc_r, 0.0);
        }
        cpu_fft
            .inverse_in_place(&mut ref_ddc[f * m_ch..(f + 1) * m_ch])
            .unwrap();
        cpu_fft
            .inverse_in_place(&mut ref_ddc_real[f * m_ch..(f + 1) * m_ch])
            .unwrap();
    }

    let mut ref_duc_ifft = ref_ddc.clone();
    for f in 0..num_frames {
        cpu_fft
            .inverse_in_place(&mut ref_duc_ifft[f * m_ch..(f + 1) * m_ch])
            .unwrap();
    }
    let mut ref_duc = vec![Complex64::new(0.0, 0.0); total];
    for f in 0..num_frames {
        let max_tap = (f + 1).min(p_taps);
        for m in 0..m_ch {
            let mut acc = Complex64::new(0.0, 0.0);
            for tap in 0..max_tap {
                let h = proto64[m + tap * m_ch] * (m_ch as f64);
                acc += ref_duc_ifft[(f - tap) * m_ch + m] * h;
            }
            ref_duc[f * m_ch + m] = acc;
        }
    }

    let ch64 = MetalChannelizer::<f64>::with_prototype(m_ch, &proto64).unwrap();
    let ch32 = MetalChannelizer::<f32>::with_prototype(m_ch, &proto32).unwrap();

    let got_ddc64 = ch64.analyze(&sig64).unwrap();
    let got_ddc32 = ch32.analyze(&sig32).unwrap();
    let got_rddc64 = ch64.analyze_real(&rsig64).unwrap();
    let got_rddc32 = ch32.analyze_real(&rsig32).unwrap();
    let got_duc64 = ch64.synthesize(&ref_ddc).unwrap();
    let ref_ddc32: Vec<Complex32> = ref_ddc
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect();
    let got_duc32 = ch32.synthesize(&ref_ddc32).unwrap();

    assert!(rel_l2_c64(&got_ddc64, &ref_ddc) < 1e-11);
    assert!(rel_l2_c32(&got_ddc32, &ref_ddc) < 1e-5);
    assert!(rel_l2_c64(&got_rddc64, &ref_ddc_real) < 1e-11);
    assert!(rel_l2_c32(&got_rddc32, &ref_ddc_real) < 1e-5);
    assert!(rel_l2_c64(&got_duc64, &ref_duc) < 1e-11);
    assert!(rel_l2_c32(&got_duc32, &ref_duc) < 1e-5);

    // Channel-major layout check (`[M][num_frames]`)
    let mut ws = MetalWorkspace::with_context(ch64.context());
    let mut ch_major = vec![Complex64::new(0.0, 0.0); total];
    ch64.analyze_channel_major_with(&sig64, &mut ch_major, &mut ws)
        .unwrap();
    for f in 0..num_frames {
        for m in 0..m_ch {
            assert!((ch_major[m * num_frames + f] - ref_ddc[f * m_ch + m]).norm() < 1e-11);
        }
    }
}

#[test]
fn metal_fused_end_to_end_dsp_graph_single_command_buffer() {
    let Some(ctx) = require_metal() else {
        return;
    };

    // Build ONE single `MetalFftGraph` / `PreparedMetalGraph` chaining:
    //   wideband_in -> MetalChannelizer (M=8, channel-major [8 x 256])
    //               -> MetalCztPlan (Zoom-FFT across all 8 channels -> [8 x 64])
    //               -> MetalNufftPlan1D (batched Type-1 NUFFT across all 8 channels -> [8 x 64])
    //               -> encode_complex_to_real ([8 x 256] real)
    //                  -> MetalWelchPlan (batched Welch PSD across all 8 channels)
    //                  -> MetalStftPlan (batched STFT across all 8 channels)
    //                  -> MetalConvolver (fused SRAM convolution on channel 0)
    // Executes in ONE command buffer with 0 mid-pipeline host syncs and positive transient aliasing!
    let m_ch = 8usize;
    let num_frames = 256usize;
    let total = m_ch * num_frames;
    let zoom_out_len = 64usize;
    let nufft_modes = 64usize;

    let chan = MetalChannelizer::<f32>::new(m_ch, 12, 95.0, 0.85).unwrap();
    let czt = MetalCztPlan::<f32>::zoom_fft(num_frames, zoom_out_len, -0.15, 0.15, true).unwrap();
    let nufft = MetalNufftPlan1D::<f32>::new(nufft_modes, NufftOptions::new(1e-6)).unwrap();
    let hann: Vec<f32> = (0..64)
        .map(|i| (0.5 - 0.5 * (TAU * (i as f64) / 64.0).cos()) as f32)
        .collect();
    let welch = MetalWelchPlan::<f32>::new(&hann, 32, 64, true, true).unwrap();
    let stft = MetalStftPlan::<f32>::new(&hann, 32, 64, false).unwrap();
    let fir = vec![0.125_f32; 8];
    let conv = MetalConvolver::<f32>::new(num_frames, &fir).unwrap();

    let wideband: Vec<Complex32> = (0..total)
        .map(|i| {
            let t = i as f64;
            let ph = TAU * (2.0 / (m_ch as f64) + 0.013) * t;
            Complex32::new(
                (ph.cos() + 0.25 * (t * 0.11).sin()) as f32,
                (ph.sin() - 0.15 * (t * 0.07).cos()) as f32,
            )
        })
        .collect();
    let x_pts: Vec<f32> = (0..num_frames)
        .map(|j| (-PI + TAU * ((j as f64) + 0.31) / (num_frames as f64)) as f32)
        .collect();

    let mut wb_buf = ctx.alloc_shared_bytes(total * 8).unwrap();
    let mut x_buf = ctx.alloc_shared_bytes(num_frames * 4).unwrap();
    let mut conv_io_buf = ctx.alloc_shared_bytes(conv.nfft() * 4).unwrap();
    let zoom_out_buf = ctx.alloc_shared_bytes(m_ch * zoom_out_len * 8).unwrap();
    let nufft_out_buf = ctx.alloc_shared_bytes(m_ch * nufft_modes * 8).unwrap();
    let welch_out_buf = ctx.alloc_shared_bytes(m_ch * welch.bins() * 4).unwrap();
    let stft_frames = stft.frame_count(num_frames);
    let stft_out_buf = ctx
        .alloc_shared_bytes(m_ch * stft_frames * stft.freq_bins() * 8)
        .unwrap();

    upload_complex_shared(&wideband, &mut wb_buf).unwrap();
    upload_real_shared(&x_pts, &mut x_buf).unwrap();
    let conv_slice = conv_io_buf.as_mut_slice::<f32>(conv.nfft());
    conv_slice.fill(0.0);
    for (dst, src) in conv_slice.iter_mut().zip(wideband.iter().take(num_frames)) {
        *dst = src.re;
    }

    let mut graph = MetalFftGraph::with_context(ctx);
    let t_subbands = graph.alloc_transient(total * 8).unwrap();
    let t_real = graph.alloc_transient(total * 4).unwrap();

    graph
        .encode_channelize(
            &chan,
            &wb_buf,
            t_subbands,
            GraphScratch::Auto,
            num_frames,
            true,
        )
        .unwrap();
    graph
        .encode_czt(&czt, t_subbands, &zoom_out_buf, GraphScratch::Auto, m_ch)
        .unwrap();
    graph
        .encode_nufft_type1(
            &nufft,
            &x_buf,
            t_subbands,
            &nufft_out_buf,
            num_frames,
            m_ch,
            Direction::Forward,
        )
        .unwrap();
    graph
        .encode_complex_to_real::<f32>(t_subbands, t_real, total)
        .unwrap();
    graph
        .encode_welch(
            &welch,
            t_real,
            &welch_out_buf,
            GraphScratch::Auto,
            num_frames,
            m_ch,
            1000.0_f32,
            true,
        )
        .unwrap();
    graph
        .encode_stft(
            &stft,
            t_real,
            &stft_out_buf,
            GraphScratch::Auto,
            num_frames,
            m_ch,
        )
        .unwrap();
    graph
        .encode_convolve(&conv, &conv_io_buf, GraphScratch::Auto, 1)
        .unwrap();

    let mem_plan = graph.transient_memory_plan();
    assert!(
        mem_plan.savings_bytes() > 0 && mem_plan.peak_bytes() < mem_plan.unaliased_bytes(),
        "fused DSP graph must alias transient buffers: peak={} unaliased={}",
        mem_plan.peak_bytes(),
        mem_plan.unaliased_bytes()
    );

    let mut ws = MetalWorkspace::with_context(ctx);
    let prepared = graph.prepare_with_workspace(&mut ws).unwrap();
    assert!(prepared.uses_indirect_command_buffer());

    // Execute entire multi-stage DSP DAG in ONE single command buffer with ZERO host syncs mid-graph!
    // SAFETY: No CPU slice borrows any bound buffer during GPU execution.
    unsafe { prepared.execute().unwrap() };

    let mut got_zoom = vec![Complex32::new(0.0, 0.0); m_ch * zoom_out_len];
    let mut got_nufft = vec![Complex32::new(0.0, 0.0); m_ch * nufft_modes];
    let mut got_welch = vec![0.0_f32; m_ch * welch.bins()];
    let mut got_stft = vec![Complex32::new(0.0, 0.0); m_ch * stft_frames * stft.freq_bins()];
    download_complex_shared(&zoom_out_buf, &mut got_zoom).unwrap();
    download_complex_shared(&nufft_out_buf, &mut got_nufft).unwrap();
    download_real_shared(&welch_out_buf, &mut got_welch).unwrap();
    download_complex_shared(&stft_out_buf, &mut got_stft).unwrap();

    // Independently compute every stage on CPU / standalone plans and assert exact parity!
    let mut ref_ws = MetalWorkspace::with_context(ctx);
    let mut ref_subbands = vec![Complex32::new(0.0, 0.0); total];
    chan.analyze_channel_major_with(&wideband, &mut ref_subbands, &mut ref_ws)
        .unwrap();

    let cpu_czt = CztPlan::<f64>::zoom_fft(num_frames, zoom_out_len, -0.15, 0.15, true).unwrap();
    let mut ref_zoom = Vec::with_capacity(m_ch * zoom_out_len);
    for ch in 0..m_ch {
        let row: Vec<Complex64> = ref_subbands[ch * num_frames..(ch + 1) * num_frames]
            .iter()
            .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
            .collect();
        ref_zoom.extend(cpu_czt.process(&row).unwrap());
    }
    assert!(
        rel_l2_c32(&got_zoom, &ref_zoom) < 1e-5,
        "fused graph Zoom-FFT stage mismatch"
    );

    let x64: Vec<f64> = x_pts.iter().map(|&v| f64::from(v)).collect();
    let mut ref_nufft = Vec::with_capacity(m_ch * nufft_modes);
    for ch in 0..m_ch {
        let row: Vec<Complex64> = ref_subbands[ch * num_frames..(ch + 1) * num_frames]
            .iter()
            .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
            .collect();
        ref_nufft.extend(exact_nufft1d_type1(
            &x64,
            &row,
            nufft_modes,
            Direction::Forward,
        ));
    }
    assert!(
        rel_l2_c32(&got_nufft, &ref_nufft) < 1e-5,
        "fused graph batched NUFFT stage mismatch"
    );

    let ref_real: Vec<f32> = ref_subbands.iter().map(|z| z.re).collect();
    let mut ref_welch = vec![0.0_f32; m_ch * welch.bins()];
    welch
        .psd_batch_with(
            &ref_real,
            &mut ref_welch,
            num_frames,
            1000.0,
            true,
            &mut ref_ws,
        )
        .unwrap();
    assert!(
        rel_l2_f32(&got_welch, &ref_welch) < 1e-5,
        "fused graph Welch stage mismatch"
    );

    let mut ref_stft = vec![Complex32::new(0.0, 0.0); m_ch * stft_frames * stft.freq_bins()];
    stft.stft_batch_with(&ref_real, &mut ref_stft, num_frames, &mut ref_ws)
        .unwrap();
    let ref_stft64: Vec<Complex64> = ref_stft
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    assert!(
        rel_l2_c32(&got_stft, &ref_stft64) < 1e-5,
        "fused graph STFT stage mismatch"
    );

    let got_conv = &conv_io_buf.as_slice::<f32>(conv.nfft())[..num_frames + fir.len() - 1];
    let mut ref_conv = vec![0.0_f64; num_frames + fir.len() - 1];
    for i in 0..num_frames {
        for (j, &h) in fir.iter().enumerate() {
            ref_conv[i + j] += f64::from(wideband[i].re) * f64::from(h);
        }
    }
    let got_conv64: Vec<f64> = got_conv.iter().map(|&v| f64::from(v)).collect();
    assert!(
        rel_l2_f64(&got_conv64, &ref_conv) < 1e-5,
        "fused graph Convolver stage mismatch"
    );
}
