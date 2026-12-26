//! Verification suite for offline-generated straight-line codelets (`tools/codelet-gen/`)
//! and host-calibrated [`FftWisdom`] / [`PlanEffort`].

use furrier_core::{
    Complex32, Complex64, Direction, FftError, FftPlan, FftWisdom, Float, PlanEffort, PlanStrategy,
    Planner, StackReq, WisdomEntry, WisdomPrecision,
};

fn exact_dft(input: &[Complex64], direction: Direction) -> Vec<Complex64> {
    let n = input.len();
    let sign = match direction {
        Direction::Forward => -1.0_f64,
        Direction::Inverse => 1.0_f64,
    };

    (0..n)
        .map(|k| {
            let mut acc = Complex64::ZERO;
            for (j, &xj) in input.iter().enumerate() {
                let kj = ((k * j) % n) as f64;
                let (s, c) = (2.0 * kj / (n as f64)).sin_cos_pi();
                acc += xj * Complex64::new(c, sign * s);
            }
            acc
        })
        .collect()
}

fn rel_l2_c64(got: &[Complex64], reference: &[Complex64]) -> f64 {
    let diff: f64 = got
        .iter()
        .zip(reference)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum();
    let norm: f64 = reference.iter().map(|z| z.norm_sqr()).sum();

    diff.sqrt() / norm.sqrt().max(1e-30)
}

#[test]
fn generated_prime_and_pfa_codelets_zero_scratch_and_exact_aos_soa() {
    let generated_sizes = [
        6usize, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 23, 24, 30, 36, 48, 60,
    ];

    for &n in &generated_sizes {
        let plan64 = FftPlan::<f64>::new(n).unwrap();
        let plan32 = FftPlan::<f32>::new(n).unwrap();

        assert_eq!(plan64.strategy(), PlanStrategy::GeneratedCodelet);
        assert_eq!(plan32.strategy(), PlanStrategy::GeneratedCodelet);
        assert_eq!(plan64.scratch_req(), StackReq::EMPTY);
        assert_eq!(plan64.split_scratch_req(), StackReq::EMPTY);
        assert_eq!(plan32.scratch_req(), StackReq::EMPTY);
        assert_eq!(plan32.split_scratch_req(), StackReq::EMPTY);

        let input: Vec<Complex64> = (0..n)
            .map(|i| {
                Complex64::new(
                    ((i as f64) * 0.37 + 0.1).sin(),
                    ((i as f64) * 0.61 - 0.3).cos(),
                )
            })
            .collect();

        for dir in [Direction::Forward, Direction::Inverse] {
            let oracle = exact_dft(&input, dir);

            // f64 AoS
            let mut aos64 = input.clone();
            plan64.process_in_place(&mut aos64, dir).unwrap();
            let err_aos64 = rel_l2_c64(&aos64, &oracle);
            assert!(
                err_aos64 < 1e-14,
                "generated AoS f64 N={n} {dir:?} err={err_aos64:.3e}"
            );

            // f64 SoA
            let mut re64: Vec<f64> = input.iter().map(|z| z.re).collect();
            let mut im64: Vec<f64> = input.iter().map(|z| z.im).collect();
            plan64
                .process_split_in_place(&mut re64, &mut im64, dir)
                .unwrap();
            let soa64: Vec<Complex64> = re64
                .into_iter()
                .zip(im64)
                .map(|(r, i)| Complex64::new(r, i))
                .collect();
            let err_soa64 = rel_l2_c64(&soa64, &oracle);
            assert!(
                err_soa64 < 1e-14,
                "generated SoA f64 N={n} {dir:?} err={err_soa64:.3e}"
            );

            // f32 AoS
            let mut aos32: Vec<Complex32> = input
                .iter()
                .map(|z| Complex32::new(z.re as f32, z.im as f32))
                .collect();
            plan32.process_in_place(&mut aos32, dir).unwrap();
            let aos32_lifted: Vec<Complex64> = aos32
                .iter()
                .map(|z| Complex64::new(z.re as f64, z.im as f64))
                .collect();
            let err_aos32 = rel_l2_c64(&aos32_lifted, &oracle);
            assert!(
                err_aos32 < 1e-6,
                "generated AoS f32 N={n} {dir:?} err={err_aos32:.3e}"
            );

            // f32 SoA
            let mut re32: Vec<f32> = input.iter().map(|z| z.re as f32).collect();
            let mut im32: Vec<f32> = input.iter().map(|z| z.im as f32).collect();
            plan32
                .process_split_in_place(&mut re32, &mut im32, dir)
                .unwrap();
            let soa32_lifted: Vec<Complex64> = re32
                .into_iter()
                .zip(im32)
                .map(|(r, i)| Complex64::new(r as f64, i as f64))
                .collect();
            let err_soa32 = rel_l2_c64(&soa32_lifted, &oracle);
            assert!(
                err_soa32 < 1e-6,
                "generated SoA f32 N={n} {dir:?} err={err_soa32:.3e}"
            );
        }
    }
}

#[test]
fn wisdom_measure_patient_json_roundtrip_and_planner_integration() {
    let mut wisdom = FftWisdom::new();
    assert!(wisdom.is_empty());

    // Measure representative sizes across fixed, generated, smooth, DIF/4-step, and prime lengths.
    let measure_sizes = [16usize, 60, 127, 256, 1024, 4096];
    wisdom
        .measure_sizes::<f64>(&measure_sizes, PlanEffort::Measure)
        .unwrap();
    wisdom.measure::<f32>(256, PlanEffort::Patient).unwrap();

    assert_eq!(wisdom.len(), measure_sizes.len() + 1);

    for &n in &measure_sizes {
        let entry = wisdom.get::<f64>(n).expect("entry recorded");
        assert_eq!(entry.len, n);
        assert_eq!(entry.precision, WisdomPrecision::F64);
        assert!(entry.measured_ns > 0);
    }

    // Export -> Import canonical JSON round-trip
    let json = wisdom.export_json();
    let restored = FftWisdom::import_json(&json).unwrap();
    assert_eq!(restored, wisdom);

    // Every plan constructed from restored wisdom produces exact DFT outputs.
    for &n in &[16usize, 60, 127, 256] {
        let input: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(((i as f64) * 0.23).cos(), ((i as f64) * 0.41).sin()))
            .collect();
        let oracle = exact_dft(&input, Direction::Forward);

        let plan = FftPlan::<f64>::with_wisdom(n, &restored).unwrap();
        let mut buf = input;
        plan.forward_in_place(&mut buf).unwrap();

        assert!(rel_l2_c64(&buf, &oracle) < 1e-13);
    }

    // Verify Planner integration (`with_wisdom`, `export_wisdom`, `plan_fft_1d_with_effort`).
    let planner = Planner::<f64>::with_wisdom(restored.clone());
    let p_cached = planner.plan_fft_1d(256).unwrap();
    assert_eq!(
        p_cached.strategy(),
        restored.get::<f64>(256).unwrap().strategy
    );

    let p_measured = planner
        .plan_fft_1d_with_effort(512, PlanEffort::Measure)
        .unwrap();
    assert_eq!(p_measured.len(), 512);
    let exported = planner.export_wisdom();
    assert!(exported.get::<f64>(512).is_some());

    // Merge picks faster entry when keys collide
    let mut merged = FftWisdom::new();
    merged.insert(WisdomEntry {
        len: 256,
        precision: WisdomPrecision::F64,
        strategy: PlanStrategy::Stockham {
            radices: vec![8, 8, 4],
        },
        prefer_split: false,
        measured_ns: 999_999,
    });
    merged.merge(&restored);
    assert_eq!(
        merged.get::<f64>(256).unwrap().measured_ns,
        restored.get::<f64>(256).unwrap().measured_ns
    );

    // Malformed wisdom JSON & zero-length errors are rejected cleanly
    assert!(FftWisdom::import_json("{not valid").is_err());
    assert!(FftWisdom::import_json("{\"schema_version\": 99, \"entries\": []}").is_err());
    assert_eq!(
        FftPlan::<f64>::with_wisdom(0, &restored).unwrap_err(),
        FftError::ZeroLength
    );
}
