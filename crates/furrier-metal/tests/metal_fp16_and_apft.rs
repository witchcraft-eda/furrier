//! Live Apple Silicon Metal GPU verification tests for FR13:
//! - IEEE-754 binary16 conversion helpers (`f32_to_f16_bits`, `f16_bits_to_f32`, `ComplexF16`).
//! - Single-pass 32 KiB threadgroup-SRAM `FP16` complex FFT (`MetalFftPlanF16`, `2 <= N <= 8192`),
//!   `MetalFftGraph` chaining, and `MetalFlight` async double-buffered streaming.
//! - Fused single-pass `FP16` SRAM RFFT/IRFFT (`MetalRfftPlanF16`, `4 <= N <= 16384`).
//! - GPU batched Almost-Periodic Fourier Transform (`MetalApftPlan<f32>` & `MetalApftPlan<f64>`),
//!   single-command-buffer `MetalFftGraph` round-trip, and `MetalFlight` async streaming.

use furrier_core::{
    Complex32, Complex64, Direction, FftPlan, FftPlan2D, FftPlan3D, Normalization, RfftPlan,
};
use furrier_metal::{
    ComplexF16, METAL_FP16_MAX_FFT_LEN, METAL_FP16_MAX_RFFT_LEN, MetalApftPlan, MetalContext,
    MetalFftGraph, MetalFftPlan2dF16, MetalFftPlan3dF16, MetalFftPlanF16, MetalRfftPlanF16,
    MetalWorkspace, f16_bits_to_f32, f32_to_f16_bits,
};

fn require_or_get_metal_context() -> Option<&'static MetalContext> {
    if let Some(ctx) = MetalContext::global() {
        return Some(ctx);
    }

    if std::env::var("FURRIER_REQUIRE_METAL").as_deref() == Ok("1") {
        panic!("FURRIER_REQUIRE_METAL=1 is set, but MetalContext::global() is unavailable");
    }

    None
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn rel_l2_c32(a: &[Complex32], b: &[Complex32]) -> f64 {
    assert_eq!(a.len(), b.len());

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;

    for (x, y) in a.iter().zip(b.iter()) {
        let dr = (x.re - y.re) as f64;
        let di = (x.im - y.im) as f64;
        err2 += dr * dr + di * di;
        ref2 += (y.re as f64) * (y.re as f64) + (y.im as f64) * (y.im as f64);
    }

    (err2 / ref2.max(1e-30)).sqrt()
}

fn rel_l2_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y) as f64;
        err2 += d * d;
        ref2 += (y as f64) * (y as f64);
    }

    (err2 / ref2.max(1e-30)).sqrt()
}

#[test]
fn ieee754_binary16_conversion_roundtrip_and_edge_cases() {
    assert_eq!(f32_to_f16_bits(0.0), 0x0000);
    assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
    assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
    assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
    assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
    assert_eq!(f32_to_f16_bits(70_000.0), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
    assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

    assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
    assert_eq!(f16_bits_to_f32(0x7BFF), 65_504.0);
    assert_eq!(f16_bits_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal 2^-24
    assert_eq!(f32_to_f16_bits(5.960_464_5e-8), 0x0001);
    assert_eq!(f16_bits_to_f32(0x0400), 6.103_515_6e-5); // smallest normal 2^-14

    // Exhaustive round-trip over every non-NaN 16-bit bit pattern (`0..=65535`).
    for bits in 0u16..=u16::MAX {
        let f = f16_bits_to_f32(bits);
        if !f.is_nan() {
            assert_eq!(
                f32_to_f16_bits(f),
                bits,
                "failed round-trip for 0x{bits:04X}"
            );
        }
    }
}

#[test]
fn metal_fp16_sram_fft_up_to_8192_graph_and_flight_streaming() {
    let Some(ctx) = require_or_get_metal_context() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);
    let mut seed = 0xF160_0001_u64;

    for &n in &[
        2usize,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        METAL_FP16_MAX_FFT_LEN,
    ] {
        let batch = if n >= 2048 { 4 } else { 8 };
        // Scale input amplitude down by 1 / sqrt(N) so unnormalized forward FFT stays comfortably
        // inside binary16 normal range `[-65504, +65504]`.
        let amp = 0.5 / (n as f64).sqrt();

        let input_f32: Vec<Complex32> = (0..batch * n)
            .map(|_| Complex32::new((amp * lcg(&mut seed)) as f32, (amp * lcg(&mut seed)) as f32))
            .collect();

        // CPU reference starting from the exact binary16-quantized input.
        let mut cpu_ref: Vec<Complex32> = input_f32
            .iter()
            .map(|&z| ComplexF16::from_complex32(z).to_complex32())
            .collect();
        let cpu_plan = FftPlan::<f32>::new(n).unwrap();
        for lane in cpu_ref.chunks_exact_mut(n) {
            cpu_plan.forward_in_place(lane).unwrap();
        }

        let gpu_plan = MetalFftPlanF16::with_context(ctx, n).unwrap();
        let mut gpu_out = input_f32.clone();
        gpu_plan
            .transform_batch_f32(
                &mut gpu_out,
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut ws,
            )
            .unwrap();

        let fwd_err = rel_l2_c32(&gpu_out, &cpu_ref);
        assert!(
            fwd_err < 3e-3,
            "FP16 SRAM FFT N={n}: forward rel_l2={fwd_err:.3e}"
        );

        // Normalized inverse round-trip back to input.
        gpu_plan
            .transform_batch_f32(
                &mut gpu_out,
                batch,
                Direction::Inverse,
                Normalization::Normalized,
                &mut ws,
            )
            .unwrap();

        let quant_in: Vec<Complex32> = input_f32
            .iter()
            .map(|&z| ComplexF16::from_complex32(z).to_complex32())
            .collect();
        let rt_err = rel_l2_c32(&gpu_out, &quant_in);
        assert!(
            rt_err < 5e-3,
            "FP16 SRAM FFT N={n}: round-trip rel_l2={rt_err:.3e}"
        );
    }

    // Verify single-command-buffer `MetalFftGraph` forward + inverse chaining at N = 8192.
    let n = METAL_FP16_MAX_FFT_LEN;
    let batch = 4usize;
    let plan = MetalFftPlanF16::with_context(ctx, n).unwrap();
    let amp = 0.4 / (n as f64).sqrt();
    let orig: Vec<ComplexF16> = (0..batch * n)
        .map(|_| ComplexF16::from_f32((amp * lcg(&mut seed)) as f32, (amp * lcg(&mut seed)) as f32))
        .collect();

    let mut gpu_buf = ctx.alloc_shared::<ComplexF16>(orig.len()).unwrap();
    gpu_buf
        .as_mut_slice::<ComplexF16>(orig.len())
        .copy_from_slice(&orig);

    let mut graph = MetalFftGraph::with_context(ctx);
    plan.encode_shared(
        &gpu_buf,
        batch,
        Direction::Forward,
        Normalization::Unnormalized,
        &mut graph,
    )
    .unwrap();
    plan.encode_shared(
        &gpu_buf,
        batch,
        Direction::Inverse,
        Normalization::Normalized,
        &mut graph,
    )
    .unwrap();
    // SAFETY: No CPU slices borrow `gpu_buf` during GPU command-buffer execution.
    unsafe { graph.execute().unwrap() };

    let back_f32: Vec<Complex32> = gpu_buf
        .as_slice::<ComplexF16>(orig.len())
        .iter()
        .map(|z| z.to_complex32())
        .collect();
    let orig_f32: Vec<Complex32> = orig.iter().map(|z| z.to_complex32()).collect();
    assert!(rel_l2_c32(&back_f32, &orig_f32) < 5e-3);

    // Verify double-buffered `MetalFlight` async streaming across multiple chunks.
    let stream_plan = MetalFftPlanF16::with_context(ctx, 1024).unwrap();
    let stream_batch = 19usize;
    let stream_orig: Vec<ComplexF16> = (0..stream_batch * 1024)
        .map(|_| {
            ComplexF16::from_f32(
                (0.02 * lcg(&mut seed)) as f32,
                (0.02 * lcg(&mut seed)) as f32,
            )
        })
        .collect();

    let mut stream_data = stream_orig.clone();
    stream_plan
        .transform_stream_f16(
            &mut stream_data,
            4,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();

    let mut sync_data = stream_orig;
    stream_plan
        .forward_batch_f16(&mut sync_data, stream_batch, &mut ws)
        .unwrap();
    assert_eq!(stream_data, sync_data);
}

#[test]
fn metal_fp16_fused_sram_rfft_up_to_16384() {
    let Some(ctx) = require_or_get_metal_context() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);
    let mut seed = 0xF161_0002_u64;

    for &n in &[
        4usize,
        8,
        16,
        64,
        256,
        1024,
        4096,
        8192,
        METAL_FP16_MAX_RFFT_LEN,
    ] {
        let batch = if n >= 4096 { 3 } else { 6 };
        let spec_len = n / 2 + 1;
        let amp = 0.5 / (n as f64).sqrt();

        let input: Vec<f32> = (0..batch * n)
            .map(|_| (amp * lcg(&mut seed)) as f32)
            .collect();
        let quant_in: Vec<f32> = input
            .iter()
            .map(|&v| f16_bits_to_f32(f32_to_f16_bits(v)))
            .collect();

        let cpu_rfft = RfftPlan::<f32>::new(n).unwrap();
        let mut cpu_spec = vec![Complex32::new(0.0, 0.0); batch * spec_len];
        for (lane_in, lane_out) in quant_in
            .chunks_exact(n)
            .zip(cpu_spec.chunks_exact_mut(spec_len))
        {
            lane_out.copy_from_slice(&cpu_rfft.forward(lane_in).unwrap());
        }

        let gpu_rfft = MetalRfftPlanF16::with_context(ctx, n).unwrap();
        let mut gpu_spec = vec![Complex32::new(0.0, 0.0); batch * spec_len];
        gpu_rfft
            .forward_batch_f32(&input, &mut gpu_spec, batch, &mut ws)
            .unwrap();

        let fwd_err = rel_l2_c32(&gpu_spec, &cpu_spec);
        assert!(
            fwd_err < 4e-3,
            "FP16 fused SRAM RFFT N={n}: forward rel_l2={fwd_err:.3e}"
        );

        let mut recon = vec![0.0_f32; batch * n];
        gpu_rfft
            .inverse_normalized_batch_f32(&gpu_spec, &mut recon, batch, &mut ws)
            .unwrap();

        let rt_err = rel_l2_f32(&recon, &quant_in);
        assert!(
            rt_err < 5e-3,
            "FP16 fused SRAM IRFFT N={n}: round-trip rel_l2={rt_err:.3e}"
        );
    }
}

#[test]
fn metal_apft_batched_f32_ds_graph_and_flight_streaming() {
    let Some(ctx) = require_or_get_metal_context() else {
        return;
    };

    // Build an exact orthonormal real trigonometric APFT matrix pair (unitary discrete Fourier
    // basis on `N_s = 2*H` uniform samples => `Γ^+ = (1 / N_s) Γ^T` with `κ(Γ) == 1.0`).
    let num_tones = 25usize;
    let num_real = 2 * num_tones - 1; // 49
    let num_samples = 64usize;
    let sqrt2 = core::f64::consts::SQRT_2;
    let tau = core::f64::consts::TAU;

    let mut inv_mat = vec![0.0_f64; num_samples * num_real];
    let mut fwd_mat = vec![0.0_f64; num_real * num_samples];

    for n in 0..num_samples {
        inv_mat[n * num_real] = 1.0;
        fwd_mat[n] = 1.0 / (num_samples as f64);

        for m in 1..num_tones {
            let angle = tau * (m as f64) * (n as f64) / (num_samples as f64);
            let (s, c) = angle.sin_cos();
            let vc = sqrt2 * c;
            let vs = -sqrt2 * s;

            inv_mat[n * num_real + (2 * m - 1)] = vc;
            inv_mat[n * num_real + (2 * m)] = vs;

            fwd_mat[(2 * m - 1) * num_samples + n] = vc / (num_samples as f64);
            fwd_mat[(2 * m) * num_samples + n] = vs / (num_samples as f64);
        }
    }

    let mut seed = 0xAF13_0003_u64;
    let batch = 37usize;
    let mut specs_f64 = vec![Complex64::new(0.0, 0.0); batch * num_tones];
    let mut specs_f32 = vec![Complex32::new(0.0, 0.0); batch * num_tones];

    for b in 0..batch {
        let dc = lcg(&mut seed);
        specs_f64[b * num_tones] = Complex64::new(dc, 0.0);
        specs_f32[b * num_tones] = Complex32::new(dc as f32, 0.0);

        for m in 1..num_tones {
            let re = lcg(&mut seed);
            let im = lcg(&mut seed);
            specs_f64[b * num_tones + m] = Complex64::new(re, im);
            specs_f32[b * num_tones + m] = Complex32::new(re as f32, im as f32);
        }
    }

    let mut ws = MetalWorkspace::with_context(ctx);

    // 1. FP32 batched round-trip + MetalFlight streaming parity.
    let plan32 =
        MetalApftPlan::<f32>::with_context(ctx, num_tones, num_samples, &inv_mat, &fwd_mat)
            .unwrap();
    let mut samp32 = vec![0.0_f32; batch * num_samples];
    let mut back32 = vec![Complex32::new(0.0, 0.0); batch * num_tones];

    plan32
        .freq_to_time_batch(&specs_f32, &mut samp32, batch, &mut ws)
        .unwrap();
    plan32
        .time_to_freq_batch(&samp32, &mut back32, batch, &mut ws)
        .unwrap();
    assert!(rel_l2_c32(&back32, &specs_f32) < 1e-5);

    let mut samp32_stream = vec![0.0_f32; batch * num_samples];
    let mut back32_stream = vec![Complex32::new(0.0, 0.0); batch * num_tones];
    plan32
        .freq_to_time_stream(&specs_f32, &mut samp32_stream, 8)
        .unwrap();
    plan32
        .time_to_freq_stream(&samp32_stream, &mut back32_stream, 8)
        .unwrap();
    assert_eq!(samp32_stream, samp32);
    assert_eq!(back32_stream, back32);

    // 2. Double-single (~48-bit `f64`) batched round-trip + single-command-buffer `MetalFftGraph`.
    let plan64 =
        MetalApftPlan::<f64>::with_context(ctx, num_tones, num_samples, &inv_mat, &fwd_mat)
            .unwrap();
    let mut samp64 = vec![0.0_f64; batch * num_samples];
    let mut back64 = vec![Complex64::new(0.0, 0.0); batch * num_tones];

    plan64
        .freq_to_time_batch(&specs_f64, &mut samp64, batch, &mut ws)
        .unwrap();
    plan64
        .time_to_freq_batch(&samp64, &mut back64, batch, &mut ws)
        .unwrap();

    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for (a, b) in back64.iter().zip(specs_f64.iter()) {
        err2 += (*a - *b).norm_sqr();
        ref2 += b.norm_sqr();
    }
    let rel64 = (err2 / ref2).sqrt();
    assert!(
        rel64 < 1e-12,
        "MetalApftPlan DS round-trip rel_l2={rel64:.3e}"
    );

    // Streaming `MetalFlight` parity for DS.
    let mut samp64_stream = vec![0.0_f64; batch * num_samples];
    let mut back64_stream = vec![Complex64::new(0.0, 0.0); batch * num_tones];
    plan64
        .freq_to_time_stream(&specs_f64, &mut samp64_stream, 9)
        .unwrap();
    plan64
        .time_to_freq_stream(&samp64_stream, &mut back64_stream, 9)
        .unwrap();
    assert_eq!(samp64_stream, samp64);
    assert_eq!(back64_stream, back64);

    // Single-command-buffer `MetalFftGraph` chaining (`freq_to_time -> time_to_freq`) with
    // aliased transient buffer!
    let spec_bytes = batch * num_tones * size_of::<[f32; 4]>();
    let samp_bytes = batch * num_samples * size_of::<[f32; 2]>();

    let mut in_buf = ctx.alloc_shared_bytes(spec_bytes).unwrap();
    let out_buf = ctx.alloc_shared_bytes(spec_bytes).unwrap();
    {
        let dst = in_buf.as_mut_slice::<[f32; 4]>(batch * num_tones);
        for (d, s) in dst.iter_mut().zip(specs_f64.iter()) {
            let r = furrier_metal::f64_to_ds(s.re);
            let i = furrier_metal::f64_to_ds(s.im);
            *d = [r[0], r[1], i[0], i[1]];
        }
    }

    let mut graph = MetalFftGraph::with_context(ctx);
    let tmp_samples = graph.alloc_transient(samp_bytes).unwrap();
    plan64
        .encode_freq_to_time_shared(&in_buf, tmp_samples, batch, &mut graph)
        .unwrap();
    plan64
        .encode_time_to_freq_shared(tmp_samples, &out_buf, batch, &mut graph)
        .unwrap();
    // SAFETY: No CPU slices borrow `in_buf` or `out_buf` during GPU command-buffer execution.
    unsafe { graph.execute_with_workspace(&mut ws).unwrap() };

    let out_raw = out_buf.as_slice::<[f32; 4]>(batch * num_tones);
    for (raw, expected) in out_raw.iter().zip(back64.iter()) {
        let got = Complex64::new(
            furrier_metal::ds_to_f64([raw[0], raw[1]]),
            furrier_metal::ds_to_f64([raw[2], raw[3]]),
        );
        assert!((got - *expected).norm() < 1e-13);
    }
}

#[test]
fn metal_fp16_2d_and_3d_fft_parity_and_icb() {
    let Some(ctx) = require_or_get_metal_context() else {
        return;
    };

    let mut ws = MetalWorkspace::with_context(ctx);
    let mut seed = 0xF162_0004_u64;

    // 2D FP16 complex FFT across rectangular, square, and degenerate shapes.
    for &(rows, cols) in &[(16usize, 32usize), (64, 64), (1, 16), (16, 1)] {
        let batch = 3usize;
        let plane = rows * cols;
        let amp = 0.5 / (plane as f64).sqrt();

        let input: Vec<Complex32> = (0..batch * plane)
            .map(|_| Complex32::new((amp * lcg(&mut seed)) as f32, (amp * lcg(&mut seed)) as f32))
            .collect();
        let quant: Vec<Complex32> = input
            .iter()
            .map(|&z| ComplexF16::from_complex32(z).to_complex32())
            .collect();

        let cpu2d = FftPlan2D::<f32>::new(rows, cols).unwrap();
        let mut cpu_ref = quant.clone();
        for lane in cpu_ref.chunks_exact_mut(plane) {
            cpu2d.forward_in_place(lane).unwrap();
        }

        let gpu2d = MetalFftPlan2dF16::with_context(ctx, rows, cols).unwrap();
        let mut gpu_out = input.clone();
        gpu2d
            .transform_batch_f32(
                &mut gpu_out,
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut ws,
            )
            .unwrap();

        let fwd_err = rel_l2_c32(&gpu_out, &cpu_ref);
        assert!(
            fwd_err < 5e-3,
            "MetalFftPlan2dF16 ({rows}x{cols}) fwd rel_l2={fwd_err:.3e}"
        );

        gpu2d
            .transform_batch_f32(
                &mut gpu_out,
                batch,
                Direction::Inverse,
                Normalization::Normalized,
                &mut ws,
            )
            .unwrap();

        let rt_err = rel_l2_c32(&gpu_out, &quant);
        assert!(
            rt_err < 8e-3,
            "MetalFftPlan2dF16 ({rows}x{cols}) rt rel_l2={rt_err:.3e}"
        );
    }

    // 3D FP16 complex FFT across general 3-cyclic-transpose and degenerate unit-axis shapes.
    for &(d0, d1, d2) in &[(8usize, 16usize, 32usize), (16, 16, 16), (1, 8, 16)] {
        let batch = 2usize;
        let vol = d0 * d1 * d2;
        let amp = 0.5 / (vol as f64).sqrt();

        let input: Vec<Complex32> = (0..batch * vol)
            .map(|_| Complex32::new((amp * lcg(&mut seed)) as f32, (amp * lcg(&mut seed)) as f32))
            .collect();
        let quant: Vec<Complex32> = input
            .iter()
            .map(|&z| ComplexF16::from_complex32(z).to_complex32())
            .collect();

        let cpu3d = FftPlan3D::<f32>::new(d0, d1, d2).unwrap();
        let mut cpu_ref = quant.clone();
        for lane in cpu_ref.chunks_exact_mut(vol) {
            cpu3d.forward_in_place(lane).unwrap();
        }

        let gpu3d = MetalFftPlan3dF16::with_context(ctx, d0, d1, d2).unwrap();
        let mut gpu_out = input.clone();
        gpu3d
            .transform_batch_f32(
                &mut gpu_out,
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut ws,
            )
            .unwrap();

        let fwd_err = rel_l2_c32(&gpu_out, &cpu_ref);
        assert!(
            fwd_err < 8e-3,
            "MetalFftPlan3dF16 ({d0}x{d1}x{d2}) fwd rel_l2={fwd_err:.3e}"
        );

        gpu3d
            .transform_batch_f32(
                &mut gpu_out,
                batch,
                Direction::Inverse,
                Normalization::Normalized,
                &mut ws,
            )
            .unwrap();

        let rt_err = rel_l2_c32(&gpu_out, &quant);
        assert!(
            rt_err < 1.2e-2,
            "MetalFftPlan3dF16 ({d0}x{d1}x{d2}) rt rel_l2={rt_err:.3e}"
        );
    }

    // Verify hardware ICB `prepare_shared` on MetalFftPlan3dF16.
    let plan3d = MetalFftPlan3dF16::with_context(ctx, 16, 16, 16).unwrap();
    let data = ctx.alloc_shared::<ComplexF16>(16 * 16 * 16).unwrap();
    let scr = ctx.alloc_shared_bytes(plan3d.scratch_bytes(1)).unwrap();
    let prep = plan3d
        .prepare_shared(
            &data,
            Some(&scr),
            1,
            Direction::Forward,
            Normalization::Unnormalized,
        )
        .unwrap();
    assert!(prep.uses_indirect_command_buffer());

    // SAFETY: Buffers are exclusively owned here during synchronous execution.
    unsafe { prep.execute().unwrap() };
}
