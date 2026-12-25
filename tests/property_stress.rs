//! Randomized property and adversarial stress tests covering arbitrary 1D/ND shapes,
//! strided batches, tight `MemStack` exact-byte bounds, arbitrary-contour CZT, and
//! non-finite / subnormal IEEE-754 inputs across core and spectral modules.

use std::f64::consts::TAU;

use furrier::core::{
    Complex64, CztPlan, DctNorm, DctPlan, DctType, Direction, DstPlan, DstType, FftPlan, FftPlanNd,
    MemBuffer, MemStack, RfftPlan, RfftPlanNd,
};
#[cfg(feature = "spectral")]
use furrier::spectral::{
    LombScargleNorm, MultitaperOptions, PartitionedConvolver, StftOptions, StreamingStft,
    StreamingWelch, WelchOptions, complex_cepstrum, dpss, lomb_scargle,
    minimum_phase_from_magnitude, multitaper_psd, real_cepstrum, resample_fft,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        let u = bits * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn next_range(&mut self, lo: usize, hi_inclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_inclusive - lo + 1)
    }

    fn complex_vec(&mut self, len: usize) -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(self.next_f64(), self.next_f64()))
            .collect()
    }

    fn real_vec(&mut self, len: usize) -> Vec<f64> {
        (0..len).map(|_| self.next_f64()).collect()
    }
}

fn rel_l2_c64(got: &[Complex64], want: &[Complex64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (a, b) in got.iter().zip(want.iter()) {
        let dr = a.re - b.re;
        let di = a.im - b.im;
        num += dr * dr + di * di;
        den += b.re * b.re + b.im * b.im;
    }

    (num / den.max(1e-30)).sqrt()
}

#[test]
fn randomized_1d_linearity_shift_parseval_and_tight_stack_bounds() {
    let mut rng = SplitMix64::new(0xfeed_face_cafe_0001);

    // 48 randomized lengths across smooth, odd composite, and prime numbers up to 521
    let mut lengths = vec![1usize, 2, 3, 5, 7, 13, 17, 31, 64, 127, 128, 257, 509];
    for _ in 0..35 {
        lengths.push(rng.next_range(4, 520));
    }

    for n in lengths {
        let plan = FftPlan::<f64>::new(n).unwrap();
        let x = rng.complex_vec(n);
        let y = rng.complex_vec(n);
        let alpha = Complex64::new(rng.next_f64(), rng.next_f64());
        let beta = Complex64::new(rng.next_f64(), rng.next_f64());

        // Exact tight MemBuffer sized to `plan.scratch_req()` with zero slack
        let mut mem = MemBuffer::new(plan.scratch_req());

        let mut fx = x.clone();
        plan.forward_with_stack(&mut fx, MemStack::new(&mut mem))
            .unwrap();

        // Out-of-place must match in-place closely on the exact same tight MemStack
        let mut fx_oop = vec![Complex64::new(0.0, 0.0); n];
        plan.forward_out_of_place(&x, &mut fx_oop, MemStack::new(&mut mem))
            .unwrap();
        assert!(
            rel_l2_c64(&fx_oop, &fx) < 1e-13,
            "out-of-place mismatch at N={n}"
        );

        let mut fy = y.clone();
        plan.forward_with_stack(&mut fy, MemStack::new(&mut mem))
            .unwrap();

        // Linearity: FFT(a*x + b*y) == a*FFT(x) + b*FFT(y)
        let mut combo: Vec<Complex64> = x
            .iter()
            .zip(y.iter())
            .map(|(&xi, &yi)| alpha * xi + beta * yi)
            .collect();
        plan.forward_with_stack(&mut combo, MemStack::new(&mut mem))
            .unwrap();

        let expected_combo: Vec<Complex64> = fx
            .iter()
            .zip(fy.iter())
            .map(|(&axi, &byi)| alpha * axi + beta * byi)
            .collect();
        assert!(
            rel_l2_c64(&combo, &expected_combo) < 1e-12,
            "linearity failure at N={n}"
        );

        // Parseval: sum |X|^2 == N * sum |x|^2
        let e_time: f64 = x.iter().map(|z| z.re * z.re + z.im * z.im).sum();
        let e_freq: f64 = fx.iter().map(|z| z.re * z.re + z.im * z.im).sum();
        let rel_e = (e_freq - (n as f64) * e_time).abs() / ((n as f64) * e_time).max(1e-30);
        assert!(rel_e < 1e-12, "Parseval failure at N={n}: {rel_e:e}");

        // Circular shift theorem: FFT(x[(i - shift) mod N])[k] == X[k] * exp(-i 2pi k shift / N)
        let shift = rng.next_range(0, n - 1);
        let mut shifted: Vec<Complex64> = (0..n).map(|i| x[(i + n - shift) % n]).collect();
        plan.forward_with_stack(&mut shifted, MemStack::new(&mut mem))
            .unwrap();

        let expected_shift: Vec<Complex64> = fx
            .iter()
            .enumerate()
            .map(|(k, &xk)| {
                let angle = -TAU * ((k * shift) as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                xk * Complex64::new(c, s)
            })
            .collect();
        assert!(
            rel_l2_c64(&shifted, &expected_shift) < 1e-12,
            "shift theorem failure at N={n}, shift={shift}"
        );

        // Normalized inverse round-trip on tight MemStack
        plan.inverse_normalized_with_stack(&mut fx, MemStack::new(&mut mem))
            .unwrap();
        assert!(
            rel_l2_c64(&fx, &x) < 1e-12,
            "inverse round-trip failure at N={n}"
        );
    }
}

#[test]
fn randomized_strided_batches_nd_and_arbitrary_contour_czt() {
    let mut rng = SplitMix64::new(0x0123_4567_89ab_cdef);

    // 1. Randomized strided batches
    for _ in 0..16 {
        let n = rng.next_range(2, 65);
        let elem_stride = rng.next_range(1, 5);
        let batch = rng.next_range(1, 7);
        let batch_stride = n * elem_stride + rng.next_range(0, 4);

        let plan = FftPlan::<f64>::new(n).unwrap();
        let total = (batch - 1) * batch_stride + (n - 1) * elem_stride + 1;
        let orig = rng.complex_vec(total);

        let mut strided = orig.clone();
        let mut mem = MemBuffer::new(plan.strided_scratch_req());
        plan.process_strided_with_stack(
            &mut strided,
            elem_stride,
            batch,
            batch_stride,
            Direction::Forward,
            MemStack::new(&mut mem),
        )
        .unwrap();

        for b in 0..batch {
            let line_in: Vec<Complex64> = (0..n)
                .map(|k| orig[b * batch_stride + k * elem_stride])
                .collect();
            let line_exp = plan.forward(&line_in).unwrap();
            let line_got: Vec<Complex64> = (0..n)
                .map(|k| strided[b * batch_stride + k * elem_stride])
                .collect();
            assert!(rel_l2_c64(&line_got, &line_exp) < 1e-12);
        }
    }

    // 2. Randomized ND complex & real tensors (ranks 1..=5, including singleton dims & axis subsets)
    let shapes: &[&[usize]] = &[
        &[19],
        &[1, 13, 1],
        &[3, 5, 7],
        &[2, 3, 4, 5],
        &[2, 2, 3, 2, 5],
        &[4, 1, 6, 3],
    ];

    for &shape in shapes {
        let cplan = FftPlanNd::<f64>::new(shape).unwrap();
        let x = rng.complex_vec(cplan.len());
        let mut mem = MemBuffer::new(cplan.scratch_req());

        let mut buf = x.clone();
        cplan
            .forward_with_stack(&mut buf, MemStack::new(&mut mem))
            .unwrap();
        cplan
            .inverse_normalized_with_stack(&mut buf, MemStack::new(&mut mem))
            .unwrap();
        assert!(rel_l2_c64(&buf, &x) < 1e-12, "FftPlanNd rt {shape:?}");

        let rplan = RfftPlanNd::<f64>::new(shape).unwrap();
        let xr = rng.real_vec(rplan.input_len());
        let mut spec = vec![Complex64::new(0.0, 0.0); rplan.spectrum_len()];
        let mut r_back = vec![0.0_f64; rplan.input_len()];

        let mut fwd_mem = MemBuffer::new(rplan.forward_scratch_req());
        let mut inv_mem = MemBuffer::new(rplan.inverse_scratch_req());

        rplan
            .forward_with_stack(&xr, &mut spec, MemStack::new(&mut fwd_mem))
            .unwrap();
        rplan
            .inverse_normalized_with_stack(&spec, &mut r_back, MemStack::new(&mut inv_mem))
            .unwrap();

        for (&a, &b) in r_back.iter().zip(xr.iter()) {
            assert!((a - b).abs() < 1e-11, "RfftPlanNd rt {shape:?}");
        }
    }

    // 3. Randomized arbitrary-contour CZT (off-unit-circle A and spiral W) vs direct O(N*M) sum
    for _ in 0..12 {
        let n = rng.next_range(5, 35);
        let m = rng.next_range(4, 30);
        let r_a = 0.85 + 0.3 * rng.next_f64().abs();
        let th_a = TAU * rng.next_f64();
        let a = Complex64::new(r_a * th_a.cos(), r_a * th_a.sin());

        // Keep spiral radius moderately close to unit circle so Bluestein's `|W|^(N^2/2)`
        // chirp dynamic range stays well-conditioned in f64 (< 1e4).
        let r_w = 0.985 + 0.03 * rng.next_f64().abs();
        let th_w = 0.15 * rng.next_f64();
        let w = Complex64::new(r_w * th_w.cos(), r_w * th_w.sin());

        let plan = CztPlan::<f64>::new(n, m, w, a).unwrap();
        let x = rng.complex_vec(n);
        let mut out = vec![Complex64::new(0.0, 0.0); m];
        let mut mem = MemBuffer::new(plan.scratch_req());
        plan.process_with_stack(&x, &mut out, MemStack::new(&mut mem))
            .unwrap();

        // Direct evaluation X[k] = sum_j x[j] * A^{-j} * W^{j*k}
        let mut oracle = vec![Complex64::new(0.0, 0.0); m];
        let inv_a = Complex64::new(1.0, 0.0) / a;

        for (k, slot) in oracle.iter_mut().enumerate() {
            let mut wk = Complex64::new(1.0, 0.0);
            for _ in 0..k {
                wk *= w;
            }

            let step = inv_a * wk;
            let mut pow = Complex64::new(1.0, 0.0);
            let mut sum = Complex64::new(0.0, 0.0);

            for &xj in &x {
                sum += xj * pow;
                pow *= step;
            }

            *slot = sum;
        }

        assert!(
            rel_l2_c64(&out, &oracle) < 1e-10,
            "CZT mismatch n={n}, m={m}"
        );
    }
}

#[test]
fn adversarial_nan_inf_and_subnormals_never_panic() {
    let cases: &[&[f64]] = &[
        &[0.0; 16],
        &[1e-315; 16],
        &[
            1e150, -1e150, 1e150, -1e150, 0.0, 1e-315, -1e-315, 0.0, 1.0, -1.0, 0.5, -0.5, 1e150,
            0.0, 0.0, 1e-315,
        ],
        &[
            f64::NAN,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
            14.0,
            15.0,
        ],
        &[
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            11.0,
            12.0,
            13.0,
        ],
    ];

    let fft = FftPlan::<f64>::new(16).unwrap();
    let rfft = RfftPlan::<f64>::new(16).unwrap();
    let dct = DctPlan::<f64>::new(16, DctType::Type2, DctNorm::Ortho).unwrap();
    let dst = DstPlan::<f64>::new(16, DstType::Type3, DctNorm::Ortho).unwrap();
    let czt = CztPlan::<f64>::zoom_fft(16, 8, 0.0, 0.25, true).unwrap();

    for (idx, &vals) in cases.iter().enumerate() {
        let c_in: Vec<Complex64> = vals.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        let c_out = fft.forward(&c_in).unwrap();
        let r_out = rfft.forward(vals).unwrap();
        let d_out = dct.process(vals).unwrap();
        let s_out = dst.process(vals).unwrap();
        let z_out = czt.process_real(vals).unwrap();

        if idx < 3 {
            // All-zero, subnormal, and large-magnitude finite inputs must stay finite!
            assert!(c_out.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
            assert!(r_out.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
            assert!(d_out.iter().all(|v| v.is_finite()));
            assert!(s_out.iter().all(|v| v.is_finite()));
            assert!(z_out.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        }

        #[cfg(feature = "spectral")]
        {
            let times: Vec<f64> = (0..vals.len()).map(|i| (i as f64) * 0.01).collect();
            let _ = lomb_scargle(&times, vals, &[1.0, 5.0], true, LombScargleNorm::Standard);
            let _ = multitaper_psd(vals, 100.0, MultitaperOptions::new(2.5));
            let _ = real_cepstrum(vals);
            let _ = complex_cepstrum(vals);
            let _ = resample_fft(vals, 24);

            let mut sw = StreamingWelch::<f64>::new(WelchOptions::new(8).with_overlap(4)).unwrap();
            sw.push(vals).unwrap();
            let _ = sw.finish(100.0);

            let mut ss =
                StreamingStft::<f64>::new(StftOptions::new(8, 4).with_center(false)).unwrap();
            let _ = ss.push(vals).unwrap();

            let mut upols = PartitionedConvolver::<f64>::new(&[1.0, -0.5, 0.25], 8).unwrap();
            let mut y = vec![0.0_f64; 8];
            upols.process_block(&vals[..8], &mut y).unwrap();
        }
    }

    #[cfg(feature = "spectral")]
    {
        // Edge-case checks on DPSS and minimum-phase reconstruction
        let slep = dpss::<f64>(1, 0.25, 1).unwrap();
        assert_eq!(slep.taper(0), &[1.0]);

        let flat_zero = [0.0_f64; 9];
        let mp = minimum_phase_from_magnitude(&flat_zero, 16).unwrap();
        assert!(mp.iter().all(|v| v.is_finite()));
    }
}
