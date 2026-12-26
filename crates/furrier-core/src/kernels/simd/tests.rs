use super::*;
use crate::twiddle::{half_twiddle, twiddle};

fn make_input<F: Float>(n: usize) -> Vec<Complex<F>> {
    (0..n)
        .map(|i| {
            let t = (i as f64) + 1.0;
            Complex::new(
                F::from_f64((t * 0.73).sin() * 2.5 - 0.4),
                F::from_f64((t * 1.19).cos() * 1.8 + 0.25),
            )
        })
        .collect()
}

fn make_twiddles<F: Float>(radix: usize, m: usize, q: usize) -> Vec<Complex<F>> {
    let rm = radix * m;
    let mut tw = Vec::with_capacity((radix - 1) * m);

    if q == 1 {
        for t in 1..radix {
            for j in 0..m {
                tw.push(twiddle(t * j, rm, false));
            }
        }
    } else {
        for j in 0..m {
            for t in 1..radix {
                tw.push(twiddle(t * j, rm, false));
            }
        }
    }

    tw
}

#[test]
fn simd_radix2_3_4_5_7_8_16_are_bit_identical_to_portable() {
    if !simd_available() {
        return;
    }

    for &(m, q) in &[(1usize, 13usize), (11, 1), (9, 7), (8, 8)] {
        for inverse in [false, true] {
            for &radix in &[2usize, 3, 4, 5, 7, 8, 16] {
                let n = radix * m * q;
                let src64 = make_input::<f64>(n);
                let tw64 = make_twiddles::<f64>(radix, m, q);
                let mut p_dst64 = vec![MaybeUninit::uninit(); n];
                let mut s_dst64 = vec![MaybeUninit::uninit(); n];

                match radix {
                    2 => {
                        portable::stage_radix2(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix2(&src64, &mut s_dst64, m, q, &tw64, inverse));
                    }
                    3 => {
                        portable::stage_radix3(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix3(&src64, &mut s_dst64, m, q, &tw64, inverse));
                    }
                    4 => {
                        portable::stage_radix4(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix4(&src64, &mut s_dst64, m, q, &tw64, inverse));
                    }
                    5 => {
                        portable::stage_radix5(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix5(&src64, &mut s_dst64, m, q, &tw64, inverse));
                    }
                    7 => {
                        portable::stage_radix7(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix7(&src64, &mut s_dst64, m, q, &tw64, inverse));
                    }
                    8 => {
                        portable::stage_radix8(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix8(&src64, &mut s_dst64, m, q, &tw64, inverse));
                    }
                    16 => {
                        portable::stage_radix16(&src64, &mut p_dst64, m, q, &tw64, inverse);
                        assert!(try_stage_radix16(
                            &src64,
                            &mut s_dst64,
                            m,
                            q,
                            &tw64,
                            inverse
                        ));
                    }
                    _ => unreachable!(),
                }

                for i in 0..n {
                    let a = unsafe { p_dst64[i].assume_init() };
                    let b = unsafe { s_dst64[i].assume_init() };
                    #[cfg(target_arch = "aarch64")]
                    assert!(
                        (a.re - b.re).abs() <= 1e-13 * a.re.abs().max(1.0)
                            && (a.im - b.im).abs() <= 1e-13 * a.im.abs().max(1.0),
                        "f64 r={radix} m={m} q={q} inv={inverse} i={i}: {a:?} vs {b:?}"
                    );
                    #[cfg(not(target_arch = "aarch64"))]
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f64 r={radix} m={m} q={q} inv={inverse} i={i}"
                    );
                }

                let src32 = make_input::<f32>(n);
                let tw32 = make_twiddles::<f32>(radix, m, q);
                let mut p_dst32 = vec![MaybeUninit::uninit(); n];
                let mut s_dst32 = vec![MaybeUninit::uninit(); n];

                match radix {
                    2 => {
                        portable::stage_radix2(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix2(&src32, &mut s_dst32, m, q, &tw32, inverse));
                    }
                    3 => {
                        portable::stage_radix3(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix3(&src32, &mut s_dst32, m, q, &tw32, inverse));
                    }
                    4 => {
                        portable::stage_radix4(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix4(&src32, &mut s_dst32, m, q, &tw32, inverse));
                    }
                    5 => {
                        portable::stage_radix5(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix5(&src32, &mut s_dst32, m, q, &tw32, inverse));
                    }
                    7 => {
                        portable::stage_radix7(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix7(&src32, &mut s_dst32, m, q, &tw32, inverse));
                    }
                    8 => {
                        portable::stage_radix8(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix8(&src32, &mut s_dst32, m, q, &tw32, inverse));
                    }
                    16 => {
                        portable::stage_radix16(&src32, &mut p_dst32, m, q, &tw32, inverse);
                        assert!(try_stage_radix16(
                            &src32,
                            &mut s_dst32,
                            m,
                            q,
                            &tw32,
                            inverse
                        ));
                    }
                    _ => unreachable!(),
                }

                for i in 0..n {
                    let a = unsafe { p_dst32[i].assume_init() };
                    let b = unsafe { s_dst32[i].assume_init() };
                    #[cfg(target_arch = "aarch64")]
                    assert!(
                        (a.re - b.re).abs() <= 1e-5 * a.re.abs().max(1.0)
                            && (a.im - b.im).abs() <= 1e-5 * a.im.abs().max(1.0),
                        "f32 r={radix} m={m} q={q} inv={inverse} i={i}: {a:?} vs {b:?}"
                    );
                    #[cfg(not(target_arch = "aarch64"))]
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f32 r={radix} m={m} q={q} inv={inverse} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn simd_rfft_unpack_and_pack_are_bit_identical_to_portable() {
    if !simd_available() {
        return;
    }

    for &half in &[15usize, 16, 17, 32, 33] {
        let tw64: Vec<Complex<f64>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();
        let mut p64 = make_input::<f64>(half + 1);
        let mut s64 = p64.clone();
        portable::rfft_unpack_even_in_place(&mut p64, &tw64);
        assert!(try_rfft_unpack_even_in_place(&mut s64, &tw64));

        for i in 0..=half {
            #[cfg(target_arch = "aarch64")]
            assert!(
                (p64[i].re - s64[i].re).abs() <= 1e-13 * p64[i].re.abs().max(1.0)
                    && (p64[i].im - s64[i].im).abs() <= 1e-13 * p64[i].im.abs().max(1.0)
            );
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(
                (p64[i].re.to_bits(), p64[i].im.to_bits()),
                (s64[i].re.to_bits(), s64[i].im.to_bits())
            );
        }

        for scale64 in [None, Some(1.0 / ((2 * half) as f64))] {
            let mut bp64 = vec![MaybeUninit::uninit(); half];
            let mut bs64 = vec![MaybeUninit::uninit(); half];
            portable::rfft_pack_even(&p64, &tw64, &mut bp64, scale64);
            assert!(try_rfft_pack_even(&p64, &tw64, &mut bs64, scale64));

            for i in 0..half {
                let a = unsafe { bp64[i].assume_init() };
                let b = unsafe { bs64[i].assume_init() };
                #[cfg(target_arch = "aarch64")]
                assert!(
                    (a.re - b.re).abs() <= 1e-13 * a.re.abs().max(1.0)
                        && (a.im - b.im).abs() <= 1e-13 * a.im.abs().max(1.0)
                );
                #[cfg(not(target_arch = "aarch64"))]
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits())
                );
            }
        }

        let tw32: Vec<Complex<f32>> = (0..half).map(|k| half_twiddle(k, half, false)).collect();
        let mut p32 = make_input::<f32>(half + 1);
        let mut s32 = p32.clone();
        portable::rfft_unpack_even_in_place(&mut p32, &tw32);
        assert!(try_rfft_unpack_even_in_place(&mut s32, &tw32));

        for i in 0..=half {
            #[cfg(target_arch = "aarch64")]
            assert!(
                (p32[i].re - s32[i].re).abs() <= 1e-5 * p32[i].re.abs().max(1.0)
                    && (p32[i].im - s32[i].im).abs() <= 1e-5 * p32[i].im.abs().max(1.0)
            );
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(
                (p32[i].re.to_bits(), p32[i].im.to_bits()),
                (s32[i].re.to_bits(), s32[i].im.to_bits())
            );
        }

        for scale32 in [None, Some(1.0 / ((2 * half) as f32))] {
            let mut bp32 = vec![MaybeUninit::uninit(); half];
            let mut bs32 = vec![MaybeUninit::uninit(); half];
            portable::rfft_pack_even(&p32, &tw32, &mut bp32, scale32);
            assert!(try_rfft_pack_even(&p32, &tw32, &mut bs32, scale32));

            for i in 0..half {
                let a = unsafe { bp32[i].assume_init() };
                let b = unsafe { bs32[i].assume_init() };
                #[cfg(target_arch = "aarch64")]
                assert!(
                    (a.re - b.re).abs() <= 1e-5 * a.re.abs().max(1.0)
                        && (a.im - b.im).abs() <= 1e-5 * a.im.abs().max(1.0)
                );
                #[cfg(not(target_arch = "aarch64"))]
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits())
                );
            }
        }
    }
}

#[test]
fn simd_es_weights_spread_and_interp_match_scalar() {
    if !simd_available() {
        return;
    }

    let scalar_es = |z: f64, beta: f64| -> f64 {
        let omz2 = 1.0 - z * z;
        if omz2 > 0.0 {
            (beta * (omz2.sqrt() - 1.0)).exp()
        } else {
            0.0
        }
    };

    for &w in &[3usize, 5, 7, 13, 16, 20] {
        let inv_hw = 2.0 / (w as f64);

        for &beta in &[0.0, 5.2, 18.4, 36.8] {
            for &frac in &[0.0, 0.27, 0.5, 0.89] {
                let s0 = -0.5 * (w as f64) + frac;

                let mut out64 = [0.0_f64; 24];
                assert!(try_eval_es_weights(s0, inv_hw, beta, w, &mut out64));

                let mut out32 = [0.0_f32; 24];
                assert!(try_eval_es_weights(s0, inv_hw, beta, w, &mut out32));

                for m in 0..w {
                    let z = (s0 + (m as f64)) * inv_hw;
                    let want = scalar_es(z, beta);

                    let err64 = (out64[m] - want).abs();
                    assert!(
                        err64 < 1e-14,
                        "f64 ES mismatch w={w} beta={beta} m={m} z={z}: got={} want={want} err={err64:e}",
                        out64[m]
                    );

                    let err32 = (f64::from(out32[m]) - want).abs();
                    assert!(
                        err32 < 3e-6,
                        "f32 ES mismatch w={w} beta={beta} m={m} z={z}: got={} want={want} err={err32:e}",
                        out32[m]
                    );
                }

                // Spread & interp parity (f64)
                let mut dst_simd64 = make_input::<f64>(w);
                let mut dst_ref64 = dst_simd64.clone();
                let c64 = Complex::new(1.37, -0.83);

                assert!(try_spread_complex_row(&mut dst_simd64, c64, &out64[..w]));
                for (slot, &wt) in dst_ref64.iter_mut().zip(out64[..w].iter()) {
                    slot.re += c64.re * wt;
                    slot.im += c64.im * wt;
                }

                for i in 0..w {
                    assert!((dst_simd64[i].re - dst_ref64[i].re).abs() < 1e-14);
                    assert!((dst_simd64[i].im - dst_ref64[i].im).abs() < 1e-14);
                }

                let interp_simd64 = try_interp_complex_row(&dst_ref64, &out64[..w]).unwrap();
                let mut interp_ref64 = Complex::new(0.0_f64, 0.0_f64);
                for (&val, &wt) in dst_ref64.iter().zip(out64[..w].iter()) {
                    interp_ref64.re += val.re * wt;
                    interp_ref64.im += val.im * wt;
                }

                assert!((interp_simd64.re - interp_ref64.re).abs() < 1e-13);
                assert!((interp_simd64.im - interp_ref64.im).abs() < 1e-13);

                // Spread & interp parity (f32)
                let mut dst_simd32 = make_input::<f32>(w);
                let mut dst_ref32 = dst_simd32.clone();
                let c32 = Complex::new(1.37_f32, -0.83_f32);

                assert!(try_spread_complex_row(&mut dst_simd32, c32, &out32[..w]));
                for (slot, &wt) in dst_ref32.iter_mut().zip(out32[..w].iter()) {
                    slot.re += c32.re * wt;
                    slot.im += c32.im * wt;
                }

                for i in 0..w {
                    assert!((dst_simd32[i].re - dst_ref32[i].re).abs() < 1e-5);
                    assert!((dst_simd32[i].im - dst_ref32[i].im).abs() < 1e-5);
                }

                let interp_simd32 = try_interp_complex_row(&dst_ref32, &out32[..w]).unwrap();
                let mut interp_ref32 = Complex::new(0.0_f32, 0.0_f32);
                for (&val, &wt) in dst_ref32.iter().zip(out32[..w].iter()) {
                    interp_ref32.re += val.re * wt;
                    interp_ref32.im += val.im * wt;
                }

                assert!((interp_simd32.re - interp_ref32.re).abs() < 1e-5);
                assert!((interp_simd32.im - interp_ref32.im).abs() < 1e-5);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx512f_and_avx2_backends_are_bit_identical_on_zen5() {
    if !avx512f_available() {
        return;
    }
    let has_avx2 = {
        #[cfg(feature = "std")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(feature = "std"))]
        {
            cfg!(all(target_feature = "avx2", target_feature = "fma"))
        }
    };
    if !has_avx2 {
        return;
    }

    // Exercise widths >= 16 so Avx512F64x8 (8 lanes) and Avx512F32x16 (16 lanes) hit full vector loops.
    for &(m, q) in &[(1usize, 33usize), (32, 1), (17, 17)] {
        for inverse in [false, true] {
            for &radix in &[2usize, 3, 4, 5, 7, 8, 16] {
                let n = radix * m * q;
                let src64 = make_input::<f64>(n);
                let tw64 = make_twiddles::<f64>(radix, m, q);
                let mut avx2_64 = vec![MaybeUninit::uninit(); n];
                let mut avx512_64 = vec![MaybeUninit::uninit(); n];
                // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                unsafe {
                    match radix {
                        2 => {
                            backend_f64::stage_radix2(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix2(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        3 => {
                            backend_f64::stage_radix3(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix3(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        4 => {
                            backend_f64::stage_radix4(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix4(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        5 => {
                            backend_f64::stage_radix5(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix5(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        7 => {
                            backend_f64::stage_radix7(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix7(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        8 => {
                            backend_f64::stage_radix8(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix8(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        16 => {
                            backend_f64::stage_radix16(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            backend_avx512_f64::stage_radix16(
                                &src64,
                                &mut avx512_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
                for i in 0..n {
                    let a = unsafe { avx2_64[i].assume_init() };
                    let b = unsafe { avx512_64[i].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f64 AVX2 vs AVX-512F r={radix} m={m} q={q} inv={inverse} i={i}"
                    );
                }

                let src32 = make_input::<f32>(n);
                let tw32 = make_twiddles::<f32>(radix, m, q);
                let mut avx2_32 = vec![MaybeUninit::uninit(); n];
                let mut avx512_32 = vec![MaybeUninit::uninit(); n];
                // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                unsafe {
                    match radix {
                        2 => {
                            backend_f32::stage_radix2(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix2(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        3 => {
                            backend_f32::stage_radix3(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix3(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        4 => {
                            backend_f32::stage_radix4(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix4(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        5 => {
                            backend_f32::stage_radix5(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix5(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        7 => {
                            backend_f32::stage_radix7(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix7(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        8 => {
                            backend_f32::stage_radix8(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix8(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        16 => {
                            backend_f32::stage_radix16(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            backend_avx512_f32::stage_radix16(
                                &src32,
                                &mut avx512_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
                for i in 0..n {
                    let a = unsafe { avx2_32[i].assume_init() };
                    let b = unsafe { avx512_32[i].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f32 AVX2 vs AVX-512F r={radix} m={m} q={q} inv={inverse} i={i}"
                    );
                }
            }
        }
    }

    // Also verify native interleaved `avx512_aos` backend is bit-identical to AVX2/portable.
    for &(m, q) in &[(1usize, 33usize), (32, 1), (17, 17)] {
        for inverse in [false, true] {
            for &radix in &[2usize, 3, 4, 5, 7, 8, 16] {
                let n = radix * m * q;
                let src64 = make_input::<f64>(n);
                let tw64 = make_twiddles::<f64>(radix, m, q);
                let mut avx2_64 = vec![MaybeUninit::uninit(); n];
                let mut aos_64 = vec![MaybeUninit::uninit(); n];
                // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                unsafe {
                    match radix {
                        2 => {
                            backend_f64::stage_radix2(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix2(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        3 => {
                            backend_f64::stage_radix3(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix3(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        4 => {
                            backend_f64::stage_radix4(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix4(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        5 => {
                            backend_f64::stage_radix5(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix5(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        7 => {
                            backend_f64::stage_radix7(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix7(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        8 => {
                            backend_f64::stage_radix8(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix8(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        16 => {
                            backend_f64::stage_radix16(&src64, &mut avx2_64, m, q, &tw64, inverse);
                            crate::kernels::avx512_aos::backend_aos_f64::stage_radix16(
                                &src64,
                                &mut aos_64,
                                m,
                                q,
                                &tw64,
                                inverse,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
                for i in 0..n {
                    let a = unsafe { avx2_64[i].assume_init() };
                    let b = unsafe { aos_64[i].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f64 AVX2 vs AVX-512F AoS r={radix} m={m} q={q} inv={inverse} i={i}"
                    );
                }

                let src32 = make_input::<f32>(n);
                let tw32 = make_twiddles::<f32>(radix, m, q);
                let mut avx2_32 = vec![MaybeUninit::uninit(); n];
                let mut aos_32 = vec![MaybeUninit::uninit(); n];
                // SAFETY: runtime checks verified both `avx2+fma` and `avx512f`.
                unsafe {
                    match radix {
                        2 => {
                            backend_f32::stage_radix2(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix2(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        3 => {
                            backend_f32::stage_radix3(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix3(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        4 => {
                            backend_f32::stage_radix4(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix4(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        5 => {
                            backend_f32::stage_radix5(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix5(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        7 => {
                            backend_f32::stage_radix7(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix7(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        8 => {
                            backend_f32::stage_radix8(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix8(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        16 => {
                            backend_f32::stage_radix16(&src32, &mut avx2_32, m, q, &tw32, inverse);
                            crate::kernels::avx512_aos::backend_aos_f32::stage_radix16(
                                &src32,
                                &mut aos_32,
                                m,
                                q,
                                &tw32,
                                inverse,
                            );
                        }
                        _ => unreachable!(),
                    }
                }
                for i in 0..n {
                    let a = unsafe { avx2_32[i].assume_init() };
                    let b = unsafe { aos_32[i].assume_init() };
                    assert_eq!(
                        (a.re.to_bits(), a.im.to_bits()),
                        (b.re.to_bits(), b.im.to_bits()),
                        "f32 AVX2 vs AVX-512F AoS r={radix} m={m} q={q} inv={inverse} i={i}"
                    );
                }
            }
        }
    }
}
