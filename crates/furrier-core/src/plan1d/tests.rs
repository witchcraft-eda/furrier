use core::mem::MaybeUninit;

use super::cache::{
    FOUR_STEP_SMOOTH_THRESHOLD, four_step_smooth_threshold, should_use_streaming_stores,
};
use super::*;
use crate::FftWorkspace;
use crate::dct::{DctNorm, DctPlan, DctType};
use crate::plan2d::{
    padded_trans_stride, streaming_store_fence, transpose_complex_strided_from_uninit,
    transpose_complex_strided_from_uninit_streaming,
};

#[test]
fn detected_l3_and_threshold_are_sane() {
    let l3 = detected_l3_bytes();
    assert!(l3 >= 1024 * 1024, "expected L3 >= 1 MiB, got {l3}");
    let t64 = four_step_smooth_threshold::<f64>();
    let t32 = four_step_smooth_threshold::<f32>();
    assert!(t64 >= FOUR_STEP_SMOOTH_THRESHOLD);
    assert!(t32 >= FOUR_STEP_SMOOTH_THRESHOLD);
    assert!(should_use_streaming_stores::<f64>(4_194_304));
    assert!(should_use_streaming_stores::<f32>(4_194_304));
    assert!(!should_use_streaming_stores::<f64>(65_536));
    assert!(!should_use_streaming_stores::<f32>(65_536));
}

#[test]
fn streaming_transpose_matches_standard_for_all_alignments() {
    for &(rows, cols) in &[(4, 16), (8, 32), (16, 16), (17, 29), (4, 65), (8, 65)] {
        let src_stride = padded_trans_stride(cols);
        let mut src_uninit: Vec<MaybeUninit<Complex<f64>>> =
            vec![MaybeUninit::uninit(); rows * src_stride];
        for r in 0..rows {
            for c in 0..cols {
                src_uninit[r * src_stride + c]
                    .write(Complex::new((r * 100 + c) as f64, (c as f64) * -0.5));
            }
        }

        let mut expected = vec![Complex::new(0.0_f64, 0.0); cols * rows];
        // SAFETY: all `[r * src_stride + c]` initialized above.
        unsafe {
            transpose_complex_strided_from_uninit(
                &src_uninit,
                src_stride,
                &mut expected,
                rows,
                rows,
                cols,
            );
        }

        for offset in 0..8usize {
            let mut storage = vec![Complex::new(-999.0_f64, -999.0); cols * rows + offset + 4];
            let dst = &mut storage[offset..offset + cols * rows];
            // SAFETY: all `[r * src_stride + c]` initialized above.
            unsafe {
                transpose_complex_strided_from_uninit_streaming(
                    &src_uninit,
                    src_stride,
                    dst,
                    rows,
                    rows,
                    cols,
                );
            }
            streaming_store_fence();
            assert_eq!(dst, expected.as_slice(), "f64 mismatch at offset {offset}");
        }
    }

    for &(rows, cols) in &[(8, 32), (16, 32), (17, 37), (8, 65)] {
        let src_stride = padded_trans_stride(cols);
        let mut src_uninit: Vec<MaybeUninit<Complex<f32>>> =
            vec![MaybeUninit::uninit(); rows * src_stride];
        for r in 0..rows {
            for c in 0..cols {
                src_uninit[r * src_stride + c]
                    .write(Complex::new((r * 100 + c) as f32, (c as f32) * -0.25));
            }
        }

        let mut expected = vec![Complex::new(0.0_f32, 0.0); cols * rows];
        // SAFETY: all `[r * src_stride + c]` initialized above.
        unsafe {
            transpose_complex_strided_from_uninit(
                &src_uninit,
                src_stride,
                &mut expected,
                rows,
                rows,
                cols,
            );
        }

        for offset in 0..16usize {
            let mut storage = vec![Complex::new(-999.0_f32, -999.0); cols * rows + offset + 4];
            let dst = &mut storage[offset..offset + cols * rows];
            // SAFETY: all `[r * src_stride + c]` initialized above.
            unsafe {
                transpose_complex_strided_from_uninit_streaming(
                    &src_uninit,
                    src_stride,
                    dst,
                    rows,
                    rows,
                    cols,
                );
            }
            streaming_store_fence();
            assert_eq!(dst, expected.as_slice(), "f32 mismatch at offset {offset}");
        }
    }
}

#[test]
fn masked_tails_non_pow2_and_dct2_exact_roundtrip() {
    let lens = [
        3, 5, 6, 7, 9, 10, 11, 12, 14, 15, 18, 20, 25, 30, 45, 60, 100, 120, 127, 135, 360, 509,
        1000, 1500, 4800, 12000,
    ];
    let mut ws = FftWorkspace::new();

    for &n in &lens {
        let plan64 = FftPlan::<f64>::new(n).unwrap();
        let orig64: Vec<Complex<f64>> = (0..n)
            .map(|i| {
                let x = i as f64;
                Complex::new((x * 0.173).sin(), (x * 0.311).cos())
            })
            .collect();
        let mut buf64 = orig64.clone();
        plan64.forward_with(&mut buf64, &mut ws).unwrap();
        plan64.inverse_normalized_with(&mut buf64, &mut ws).unwrap();
        let err64 = orig64
            .iter()
            .zip(buf64.iter())
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
            .fold(0.0_f64, f64::max);
        assert!(err64 < 1e-12, "f64 roundtrip failed for n={n}: err={err64}");

        let plan32 = FftPlan::<f32>::new(n).unwrap();
        let orig32: Vec<Complex<f32>> = (0..n)
            .map(|i| {
                let x = i as f32;
                Complex::new((x * 0.173).sin(), (x * 0.311).cos())
            })
            .collect();
        let mut buf32 = orig32.clone();
        plan32.forward_with(&mut buf32, &mut ws).unwrap();
        plan32.inverse_normalized_with(&mut buf32, &mut ws).unwrap();
        let err32 = orig32
            .iter()
            .zip(buf32.iter())
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
            .fold(0.0_f32, f32::max);
        assert!(err32 < 2e-5, "f32 roundtrip failed for n={n}: err={err32}");
    }

    // Verify AVX-512VL masked DCT-II reorder + post across every small/odd/tail length.
    for n in (2..=65).chain([100, 127, 255, 1500]) {
        let d2_64 = DctPlan::<f64>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
        let d3_64 = DctPlan::<f64>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
        let inp64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.271).sin()).collect();
        let mut mid64 = vec![0.0_f64; n];
        let mut out64 = vec![0.0_f64; n];
        d2_64.process_with(&inp64, &mut mid64, &mut ws).unwrap();
        d3_64.process_with(&mid64, &mut out64, &mut ws).unwrap();
        let err64 = inp64
            .iter()
            .zip(out64.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err64 < 1e-12,
            "f64 DCT-II/III failed for n={n}: err={err64}"
        );

        let d2_32 = DctPlan::<f32>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
        let d3_32 = DctPlan::<f32>::new(n, DctType::Type3, DctNorm::Ortho).unwrap();
        let inp32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.271).sin()).collect();
        let mut mid32 = vec![0.0_f32; n];
        let mut out32 = vec![0.0_f32; n];
        d2_32.process_with(&inp32, &mut mid32, &mut ws).unwrap();
        d3_32.process_with(&mid32, &mut out32, &mut ws).unwrap();
        let err32 = inp32
            .iter()
            .zip(out32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(err32 < 2e-5, "f32 DCT-II/III failed for n={n}: err={err32}");
    }
}

#[test]
fn large_streaming_out_of_place_aligned_and_unaligned() {
    let mut ws = FftWorkspace::new();

    // 2M f64 triggers streaming stores on out-of-place execution.
    let n64 = 2_097_152usize;
    let plan64 = FftPlan::<f64>::new(n64).unwrap();
    let mut input64 = vec![Complex::new(0.0_f64, 0.0); n64];
    input64[0] = Complex::new(1.5, -0.5);
    input64[7] = Complex::new(-2.25, 3.0);
    input64[n64 - 11] = Complex::new(0.75, 1.25);

    let mut ip64 = input64.clone();
    plan64.forward_with(&mut ip64, &mut ws).unwrap();

    let mut oop64_storage = vec![Complex::new(0.0_f64, 0.0); n64 + 3];
    // Aligned slice (offset 0)
    plan64
        .forward_out_of_place(
            &input64,
            &mut oop64_storage[..n64],
            ws.stack_for(plan64.scratch_req()),
        )
        .unwrap();
    let err_aligned = ip64
        .iter()
        .zip(oop64_storage[..n64].iter())
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f64, f64::max);
    assert!(
        err_aligned < 1e-13,
        "2M f64 aligned streaming OOP err={err_aligned}"
    );

    // Intentionally unaligned slice (offset 1 -> +16 bytes, not 64B aligned)
    plan64
        .forward_out_of_place(
            &input64,
            &mut oop64_storage[1..n64 + 1],
            ws.stack_for(plan64.scratch_req()),
        )
        .unwrap();
    let err_unaligned = ip64
        .iter()
        .zip(oop64_storage[1..n64 + 1].iter())
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f64, f64::max);
    assert!(
        err_unaligned < 1e-13,
        "2M f64 unaligned streaming OOP err={err_unaligned}"
    );

    // 4M f32 triggers streaming stores on out-of-place FourStep Sweep 2.
    let n32 = 4_194_304usize;
    let plan32 = FftPlan::<f32>::new(n32).unwrap();
    let mut input32 = vec![Complex::new(0.0_f32, 0.0); n32];
    input32[0] = Complex::new(1.5, -0.5);
    input32[13] = Complex::new(-2.25, 3.0);
    input32[n32 - 19] = Complex::new(0.75, 1.25);

    let mut ip32 = input32.clone();
    plan32.forward_with(&mut ip32, &mut ws).unwrap();

    let mut oop32_storage = vec![Complex::new(0.0_f32, 0.0); n32 + 3];
    plan32
        .forward_out_of_place(
            &input32,
            &mut oop32_storage[1..n32 + 1],
            ws.stack_for(plan32.scratch_req()),
        )
        .unwrap();
    let err32 = ip32
        .iter()
        .zip(oop32_storage[1..n32 + 1].iter())
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0.0_f32, f32::max);
    assert!(err32 < 1e-5, "4M f32 unaligned streaming OOP err={err32}");
}
