//! Cross-library FFT accuracy and performance benchmark harness for `furrier`.
//!
//! Compares `furrier` (CPU `f64`/`f32`, `parallel`, Apple `metal` FP32 & double-single) against:
//! - FFTW3 (`FFTW_ESTIMATE` and `FFTW_MEASURE`, `f64` and `f32`)
//! - Apple Accelerate (`vDSP_DFT` / `vDSP_fft2d`, native split-complex)
//! - `pocketfft` (NumPy / SciPy C++ FFT)
//!
//! Uses FFTW `benchfft`'s standard metrics:
//! - Speed: `mflops = c * N * log2(N) / t_us` (`c = 5.0` for complex, `c = 2.5` for real)
//! - Accuracy: relative `L2` and `Linf` errors against a 106-bit double-double oracle (for small/medium N)
//!   or FFTW3 `f64` + Ergün circular time-shift residual (for large N).

mod backends;
mod oracle;

use std::fs::File;
use std::hint::black_box;
use std::io::Write;
use std::time::{Duration, Instant};

use furrier::prelude::*;
use serde::Serialize;

const SAMPLES: usize = 9;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    All,
    Accuracy,
    Bench,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
    Quick,
    Standard,
    Full,
}

#[derive(Serialize)]
struct AccuracyRow {
    category: String,
    problem: String,
    oracle: String,
    backend: String,
    rel_l2: f64,
    rel_linf: f64,
    ergun_shift_l2: Option<f64>,
}

#[derive(Serialize)]
struct BenchRow {
    category: String,
    problem: String,
    backend: String,
    median_us: f64,
    mflops: f64,
    ratio_vs_fftw: Option<f64>,
}

#[derive(Serialize)]
struct FullReport {
    accuracy: Vec<AccuracyRow>,
    benchmarks: Vec<BenchRow>,
}

fn measure_us(min_time: Duration, mut op: impl FnMut()) -> f64 {
    op(); // warmup
    let mut iters = 1usize;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            op();
        }
        let elapsed = t0.elapsed();
        if elapsed >= min_time || iters >= (1 << 20) {
            break;
        }
        iters *= 2;
    }

    let mut times = [Duration::ZERO; SAMPLES];
    for slot in &mut times {
        let t0 = Instant::now();
        for _ in 0..iters {
            op();
        }
        *slot = t0.elapsed();
    }
    times.sort_unstable();
    times[SAMPLES / 2].as_secs_f64() * 1e6 / (iters as f64)
}

#[inline]
fn mflops_complex(total_n: usize, us: f64) -> f64 {
    if total_n <= 1 || us <= 0.0 {
        return 0.0;
    }
    5.0 * (total_n as f64) * (total_n as f64).log2() / us
}

#[inline]
fn mflops_real(n: usize, us: f64) -> f64 {
    if n <= 1 || us <= 0.0 {
        return 0.0;
    }
    2.5 * (n as f64) * (n as f64).log2() / us
}

#[inline]
fn mflops_batch(batch: usize, n: usize, us: f64) -> f64 {
    if n <= 1 || us <= 0.0 {
        return 0.0;
    }
    5.0 * (batch as f64) * (n as f64) * (n as f64).log2() / us
}

fn main() {
    let mut mode = Mode::All;
    let mut suite = Suite::Standard;
    let mut json_path: Option<String> = None;
    let mut csv_path: Option<String> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = match args[i + 1].as_str() {
                    "accuracy" => Mode::Accuracy,
                    "bench" => Mode::Bench,
                    "all" => Mode::All,
                    other => panic!("unknown --mode `{other}` (expected all|accuracy|bench)"),
                };
                i += 2;
            }
            "--suite" if i + 1 < args.len() => {
                suite = match args[i + 1].as_str() {
                    "quick" => Suite::Quick,
                    "standard" => Suite::Standard,
                    "full" => Suite::Full,
                    other => panic!("unknown --suite `{other}` (expected quick|standard|full)"),
                };
                i += 2;
            }
            "--json" if i + 1 < args.len() => {
                json_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                csv_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: furrier-bench [--mode all|accuracy|bench] [--suite quick|standard|full] [--json FILE] [--csv FILE]"
                );
                return;
            }
            other => panic!("unknown argument `{other}`"),
        }
    }

    let min_time = match suite {
        Suite::Quick => Duration::from_millis(8),
        Suite::Standard => Duration::from_millis(15),
        Suite::Full => Duration::from_millis(30),
    };

    print_banner();

    let mut report = FullReport {
        accuracy: Vec::new(),
        benchmarks: Vec::new(),
    };

    if mode != Mode::Bench {
        run_accuracy_suite(suite, &mut report.accuracy);
    }
    if mode != Mode::Accuracy {
        run_bench_suite(suite, min_time, &mut report.benchmarks);
    }

    if let Some(path) = json_path {
        let mut f = File::create(&path).expect("create json output");
        serde_json::to_writer_pretty(&mut f, &report).expect("write json");
        println!("\nWrote JSON report to {path}");
    }
    if let Some(path) = csv_path {
        write_csv(&path, &report).expect("write csv");
        println!("Wrote CSV report to {path}");
    }
}

fn print_banner() {
    let mut active = vec!["furrier-cpu"];
    if MetalContext::global().is_some() {
        active.push("furrier-metal");
    }
    #[cfg(has_fftw3)]
    active.push("fftw3");
    #[cfg(has_vdsp)]
    active.push("accelerate-vdsp");
    #[cfg(has_pocketfft)]
    active.push("pocketfft");

    println!("# Furrier Cross-Library Accuracy & Benchmark Suite");
    println!("Active backends: {}", active.join(", "));
    println!();
}

// ============================================================================
// Accuracy Suite (106-bit Double-Double Oracle + FFTW3 + Ergün Shift)
// ============================================================================

fn run_accuracy_suite(suite: Suite, out: &mut Vec<AccuracyRow>) {
    println!("## 1. Accuracy vs 106-bit Double-Double Oracle (1D C2C f64 & f32)");
    println!(
        "| Size | Kind | Precision | Backend | Rel L2 | Rel Linf | Ergün Shift L2 |"
    );
    println!("|---:|---|---|---|---:|---:|---:|");

    let dd_sizes: &[(&str, usize)] = match suite {
        Suite::Quick => &[
            ("pow2", 64),
            ("pow2", 256),
            ("smooth", 120),
            ("prime", 127),
        ],
        Suite::Standard => &[
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("smooth", 120),
            ("smooth", 360),
            ("prime", 127),
            ("prime", 509),
        ],
        Suite::Full => &[
            ("pow2", 32),
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("smooth", 60),
            ("smooth", 120),
            ("smooth", 360),
            ("smooth", 1000),
            ("prime", 17),
            ("prime", 127),
            ("prime", 509),
            ("prime", 1021),
        ],
    };

    for &(kind, n) in dd_sizes {
        let input64 = oracle::rand_complex64(n, 0xA5A5_1234_u64 ^ (n as u64));
        let input32 = oracle::c64_to_c32(&input64);
        let ref_dd = oracle::dd_reference_dft(&input64, Direction::Forward);

        // --- f64 backends ---
        {
            let plan = FftPlan::<f64>::new(n).unwrap();
            let mut mem = MemBuffer::new(plan.scratch_req());
            let mut buf = input64.clone();
            plan.forward_with_stack(&mut buf, MemStack::new(&mut mem))
                .unwrap();
            let (l2, linf) = oracle::rel_errors_c64(&buf, &ref_dd);
            let ergun = oracle::ergun_shift_err_1d(&input64, |inp| {
                let mut b = inp.to_vec();
                plan.forward_with_stack(&mut b, MemStack::new(&mut mem))
                    .unwrap();
                b
            });
            record_acc(out, "c2c-1d-f64", kind, n, "dd-106bit", "furrier-f64", l2, linf, Some(ergun));
        }

        #[cfg(has_fftw3)]
        {
            let plan = backends::fftw3::Plan1DF64::new_in_place(n, backends::fftw3::FFTW_ESTIMATE);
            let mut buf = input64.clone();
            plan.execute_in_place(&mut buf);
            let (l2, linf) = oracle::rel_errors_c64(&buf, &ref_dd);
            let ergun = oracle::ergun_shift_err_1d(&input64, |inp| {
                let mut b = inp.to_vec();
                plan.execute_in_place(&mut b);
                b
            });
            record_acc(out, "c2c-1d-f64", kind, n, "dd-106bit", "fftw3-f64", l2, linf, Some(ergun));
        }

        #[cfg(has_pocketfft)]
        {
            let mut buf = vec![Complex64::ZERO; n];
            backends::pocketfft::c2c_1d_f64(&input64, &mut buf, 1);
            let (l2, linf) = oracle::rel_errors_c64(&buf, &ref_dd);
            record_acc(out, "c2c-1d-f64", kind, n, "dd-106bit", "pocketfft-f64", l2, linf, None);
        }

        #[cfg(has_vdsp)]
        if let Some(plan) = backends::vdsp::Dft1DF64::new(n) {
            let ir: Vec<f64> = input64.iter().map(|z| z.re).collect();
            let ii: Vec<f64> = input64.iter().map(|z| z.im).collect();
            let mut or = vec![0.0_f64; n];
            let mut oi = vec![0.0_f64; n];
            plan.execute_split(&ir, &ii, &mut or, &mut oi);
            let got: Vec<Complex64> = or
                .into_iter()
                .zip(oi)
                .map(|(r, i)| Complex64::new(r, i))
                .collect();
            let (l2, linf) = oracle::rel_errors_c64(&got, &ref_dd);
            record_acc(out, "c2c-1d-f64", kind, n, "dd-106bit", "vdsp-f64", l2, linf, None);
        }

        // --- Metal Double-Single (~48-bit GPU) ---
        if MetalContext::global().is_some() {
            let plan = MetalFftPlan::<f64>::new(n).unwrap();
            let mut buf = input64.clone();
            plan.forward_in_place(&mut buf).unwrap();
            let (l2, linf) = oracle::rel_errors_c64(&buf, &ref_dd);
            record_acc(out, "c2c-1d-ds", kind, n, "dd-106bit", "furrier-metal-ds", l2, linf, None);
        }

        // --- f32 backends ---
        {
            let plan = FftPlan::<f32>::new(n).unwrap();
            let mut buf = input32.clone();
            plan.forward_in_place(&mut buf).unwrap();
            let (l2, linf) = oracle::rel_errors_c64(&oracle::c32_to_c64(&buf), &ref_dd);
            record_acc(out, "c2c-1d-f32", kind, n, "dd-106bit", "furrier-f32", l2, linf, None);
        }

        if MetalContext::global().is_some() {
            let plan = MetalFftPlan::<f32>::new(n).unwrap();
            let mut buf = input32.clone();
            plan.forward_in_place(&mut buf).unwrap();
            let (l2, linf) = oracle::rel_errors_c64(&oracle::c32_to_c64(&buf), &ref_dd);
            record_acc(out, "c2c-1d-f32", kind, n, "dd-106bit", "furrier-metal-f32", l2, linf, None);
        }

        #[cfg(has_fftw3)]
        {
            let plan = backends::fftw3::Plan1DF32::new_in_place(n, backends::fftw3::FFTW_ESTIMATE);
            let mut buf = input32.clone();
            plan.execute_in_place(&mut buf);
            let (l2, linf) = oracle::rel_errors_c64(&oracle::c32_to_c64(&buf), &ref_dd);
            record_acc(out, "c2c-1d-f32", kind, n, "dd-106bit", "fftw3f-f32", l2, linf, None);
        }

        #[cfg(has_pocketfft)]
        {
            let mut buf = vec![Complex32::ZERO; n];
            backends::pocketfft::c2c_1d_f32(&input32, &mut buf, 1);
            let (l2, linf) = oracle::rel_errors_c64(&oracle::c32_to_c64(&buf), &ref_dd);
            record_acc(out, "c2c-1d-f32", kind, n, "dd-106bit", "pocketfft-f32", l2, linf, None);
        }
    }

    // Large-N agreement against FFTW3 + Ergün shift
    #[cfg(has_fftw3)]
    {
        println!("\n## 2. Large-N Accuracy vs FFTW3 f64 + Ergün Shift");
        println!("| Size | Kind | Backend | Rel L2 vs FFTW3 | Rel Linf vs FFTW3 | Ergün Shift L2 |");
        println!("|---:|---|---|---:|---:|---:|");

        let large_sizes: &[(&str, usize)] = match suite {
            Suite::Quick => &[("pow2", 4096), ("smooth", 4800), ("prime", 4093)],
            Suite::Standard => &[
                ("pow2", 4096),
                ("pow2", 16384),
                ("pow2", 65536),
                ("smooth", 4800),
                ("smooth", 12000),
                ("prime", 4093),
            ],
            Suite::Full => &[
                ("pow2", 4096),
                ("pow2", 16384),
                ("pow2", 65536),
                ("pow2", 262144),
                ("smooth", 4800),
                ("smooth", 12000),
                ("smooth", 60000),
                ("prime", 4093),
                ("prime", 16381),
            ],
        };

        for &(kind, n) in large_sizes {
            let input = oracle::rand_complex64(n, 0xBEEF_0001_u64 ^ (n as u64));
            let fftw = backends::fftw3::Plan1DF64::new_in_place(n, backends::fftw3::FFTW_ESTIMATE);
            let mut ref_out = input.clone();
            fftw.execute_in_place(&mut ref_out);

            let plan = FftPlan::<f64>::new(n).unwrap();
            let mut mem = MemBuffer::new(plan.scratch_req());
            let mut got = input.clone();
            plan.forward_with_stack(&mut got, MemStack::new(&mut mem))
                .unwrap();
            let (l2, linf) = oracle::rel_errors_c64(&got, &ref_out);
            let ergun = oracle::ergun_shift_err_1d(&input, |inp| {
                let mut b = inp.to_vec();
                plan.forward_with_stack(&mut b, MemStack::new(&mut mem))
                    .unwrap();
                b
            });
            println!("| {n} | {kind} | furrier-f64 | {l2:.3e} | {linf:.3e} | {ergun:.3e} |");
            out.push(AccuracyRow {
                category: "c2c-1d-large-f64".into(),
                problem: format!("{kind}:{n}"),
                oracle: "fftw3-f64".into(),
                backend: "furrier-f64".into(),
                rel_l2: l2,
                rel_linf: linf,
                ergun_shift_l2: Some(ergun),
            });

            if MetalContext::global().is_some() && n.is_power_of_two() && n <= 16384 {
                let ds = MetalFftPlan::<f64>::new(n).unwrap();
                let mut ds_buf = input.clone();
                ds.forward_in_place(&mut ds_buf).unwrap();
                let (l2_ds, linf_ds) = oracle::rel_errors_c64(&ds_buf, &ref_out);
                println!("| {n} | {kind} | furrier-metal-ds | {l2_ds:.3e} | {linf_ds:.3e} | — |");
                out.push(AccuracyRow {
                    category: "c2c-1d-large-ds".into(),
                    problem: format!("{kind}:{n}"),
                    oracle: "fftw3-f64".into(),
                    backend: "furrier-metal-ds".into(),
                    rel_l2: l2_ds,
                    rel_linf: linf_ds,
                    ergun_shift_l2: None,
                });
            }
        }
    }
    println!();
}

#[allow(clippy::too_many_arguments)]
fn record_acc(
    out: &mut Vec<AccuracyRow>,
    category: &str,
    kind: &str,
    n: usize,
    oracle_name: &str,
    backend: &str,
    l2: f64,
    linf: f64,
    ergun: Option<f64>,
) {
    let ergun_str = ergun
        .map(|e| format!("{e:.3e}"))
        .unwrap_or_else(|| "—".into());
    println!("| {n} | {kind} | {category} | {backend} | {l2:.3e} | {linf:.3e} | {ergun_str} |");
    out.push(AccuracyRow {
        category: category.into(),
        problem: format!("{kind}:{n}"),
        oracle: oracle_name.into(),
        backend: backend.into(),
        rel_l2: l2,
        rel_linf: linf,
        ergun_shift_l2: ergun,
    });
}

// ============================================================================
// Performance Suite (`benchfft` mflops + Median Latency)
// ============================================================================

fn run_bench_suite(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    bench_1d_c2c_f64(suite, min_time, out);
    bench_1d_c2c_f32(suite, min_time, out);
    bench_1d_r2c_f64(suite, min_time, out);
    bench_2d_c2c_f64(suite, min_time, out);
    bench_batched_c2c(suite, min_time, out);
    bench_metal_shared_extra(suite, min_time, out);
    bench_nufft_1d(suite, min_time, out);
    bench_phase34_apple_silicon(min_time, out);
}

fn bench_1d_c2c_f64(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 3. Performance: 1D Complex-to-Complex f64 (`mflops = 5 N log2(N) / us`)");
    println!(
        "| Problem | furrier (us / Mf) | furrier-split (us / Mf) | fftw3-est (us / Mf) | fftw3-meas (us / Mf) | pocketfft (us / Mf) | vDSP-split (us / Mf) | furrier / fftw-meas |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");

    let sizes: &[(&str, usize)] = match suite {
        Suite::Quick => &[
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("pow2", 4096),
            ("pow2", 16384),
            ("smooth", 120),
            ("smooth", 1000),
            ("prime", 509),
            ("prime", 521),
        ],
        Suite::Standard => &[
            ("pow2", 16),
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("pow2", 4096),
            ("pow2", 16384),
            ("pow2", 65536),
            ("smooth", 60),
            ("smooth", 120),
            ("smooth", 360),
            ("smooth", 1000),
            ("smooth", 1200),
            ("smooth", 4800),
            ("smooth", 12000),
            ("prime", 17),
            ("prime", 127),
            ("prime", 509),
            ("prime", 521),
            ("prime", 1021),
            ("prime", 4093),
        ],
        Suite::Full => &[
            ("pow2", 16),
            ("pow2", 32),
            ("pow2", 64),
            ("pow2", 128),
            ("pow2", 256),
            ("pow2", 512),
            ("pow2", 1024),
            ("pow2", 2048),
            ("pow2", 4096),
            ("pow2", 8192),
            ("pow2", 16384),
            ("pow2", 32768),
            ("pow2", 65536),
            ("pow2", 262144),
            ("smooth", 60),
            ("smooth", 120),
            ("smooth", 360),
            ("smooth", 1000),
            ("smooth", 1200),
            ("smooth", 4800),
            ("smooth", 12000),
            ("smooth", 60000),
            ("prime", 17),
            ("prime", 127),
            ("prime", 509),
            ("prime", 521),
            ("prime", 1021),
            ("prime", 4093),
            ("prime", 16381),
        ],
    };

    for &(kind, n) in sizes {
        let label = format!("{kind}:{n}");
        let input = oracle::rand_complex64(n, 0x1111_u64 ^ (n as u64));

        // furrier AoS + split-complex SoA
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());
        let mut buf = input.clone();
        let us_fur = measure_us(min_time, || {
            plan.forward_with_stack(black_box(&mut buf), MemStack::new(&mut mem))
                .unwrap();
        });
        let mf_fur = mflops_complex(n, us_fur);

        let mut split_mem = MemBuffer::new(plan.split_scratch_req());
        let mut re_split: Vec<f64> = input.iter().map(|z| z.re).collect();
        let mut im_split: Vec<f64> = input.iter().map(|z| z.im).collect();
        let us_split = measure_us(min_time, || {
            plan.forward_split_with_stack(
                black_box(&mut re_split),
                black_box(&mut im_split),
                MemStack::new(&mut split_mem),
            )
            .unwrap();
        });
        let mf_split = mflops_complex(n, us_split);

        // fftw3 estimate + measure
        #[cfg(has_fftw3)]
        let (us_fe, mf_fe, us_fm, mf_fm) = {
            let pe = backends::fftw3::Plan1DF64::new_in_place(n, backends::fftw3::FFTW_ESTIMATE);
            let mut b1 = input.clone();
            let us_e = measure_us(min_time, || pe.execute_in_place(black_box(&mut b1)));
            let pm = backends::fftw3::Plan1DF64::new_in_place(n, backends::fftw3::FFTW_MEASURE);
            let mut b2 = input.clone();
            let us_m = measure_us(min_time, || pm.execute_in_place(black_box(&mut b2)));
            (us_e, mflops_complex(n, us_e), us_m, mflops_complex(n, us_m))
        };
        #[cfg(not(has_fftw3))]
        let (us_fe, mf_fe, us_fm, mf_fm) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN);

        // pocketfft
        #[cfg(has_pocketfft)]
        let (us_pf, mf_pf) = {
            let mut out_pf = vec![Complex64::ZERO; n];
            let us = measure_us(min_time, || {
                backends::pocketfft::c2c_1d_f64(black_box(&input), black_box(&mut out_pf), 1);
            });
            (us, mflops_complex(n, us))
        };
        #[cfg(not(has_pocketfft))]
        let (us_pf, mf_pf) = (f64::NAN, f64::NAN);

        // vDSP split-complex
        #[cfg(has_vdsp)]
        let vdsp_res = backends::vdsp::Dft1DF64::new(n).map(|plan| {
            let ir: Vec<f64> = input.iter().map(|z| z.re).collect();
            let ii: Vec<f64> = input.iter().map(|z| z.im).collect();
            let mut or = vec![0.0_f64; n];
            let mut oi = vec![0.0_f64; n];
            let us = measure_us(min_time, || {
                plan.execute_split(black_box(&ir), black_box(&ii), black_box(&mut or), black_box(&mut oi));
            });
            (us, mflops_complex(n, us))
        });
        #[cfg(not(has_vdsp))]
        let vdsp_res: Option<(f64, f64)> = None;

        let ratio = if us_fm.is_finite() && us_fur > 0.0 {
            Some(us_fm / us_fur)
        } else {
            None
        };

        println!(
            "| {label:<12} | {} | {} | {} | {} | {} | {} | {} |",
            fmt_cell(Some((us_fur, mf_fur))),
            fmt_cell(Some((us_split, mf_split))),
            fmt_cell(us_fe.is_finite().then_some((us_fe, mf_fe))),
            fmt_cell(us_fm.is_finite().then_some((us_fm, mf_fm))),
            fmt_cell(us_pf.is_finite().then_some((us_pf, mf_pf))),
            fmt_cell(vdsp_res),
            ratio
                .map(|r| format!("{r:.2}x"))
                .unwrap_or_else(|| "—".into()),
        );

        push_bench(out, "c2c-1d-f64", &label, "furrier", us_fur, mf_fur, ratio);
        push_bench(
            out,
            "c2c-1d-f64",
            &label,
            "furrier-split",
            us_split,
            mf_split,
            us_fm.is_finite().then_some(us_fm / us_split),
        );
        if us_fe.is_finite() {
            push_bench(out, "c2c-1d-f64", &label, "fftw3-est", us_fe, mf_fe, Some(us_fm / us_fe));
            push_bench(out, "c2c-1d-f64", &label, "fftw3-meas", us_fm, mf_fm, Some(1.0));
        }
        if us_pf.is_finite() {
            let r = us_fm.is_finite().then_some(us_fm / us_pf);
            push_bench(out, "c2c-1d-f64", &label, "pocketfft", us_pf, mf_pf, r);
        }
        if let Some((us_v, mf_v)) = vdsp_res {
            let r = us_fm.is_finite().then_some(us_fm / us_v);
            push_bench(out, "c2c-1d-f64", &label, "vdsp-split", us_v, mf_v, r);
        }
    }
    println!();
}

fn bench_1d_c2c_f32(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 4. Performance: 1D Complex-to-Complex f32 (`mflops = 5 N log2(N) / us`)");
    println!(
        "| Problem | furrier-f32 (us / Mf) | furrier-split (us / Mf) | fftw3f-meas (us / Mf) | pocketfft-f32 (us / Mf) | vDSP-f32 (us / Mf) | furrier / fftw3f |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    let sizes: &[(&str, usize)] = match suite {
        Suite::Quick => &[("pow2", 256), ("pow2", 1024), ("pow2", 4096), ("smooth", 1000)],
        Suite::Standard => &[
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("pow2", 4096),
            ("pow2", 16384),
            ("pow2", 65536),
            ("smooth", 120),
            ("smooth", 1000),
            ("prime", 509),
        ],
        Suite::Full => &[
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("pow2", 4096),
            ("pow2", 16384),
            ("pow2", 65536),
            ("smooth", 120),
            ("smooth", 1000),
            ("smooth", 4800),
            ("prime", 509),
            ("prime", 4093),
        ],
    };

    for &(kind, n) in sizes {
        let label = format!("{kind}:{n}");
        let input = oracle::c64_to_c32(&oracle::rand_complex64(n, 0x2222_u64 ^ (n as u64)));

        let plan = FftPlan::<f32>::new(n).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());
        let mut buf = input.clone();
        let us_fur = measure_us(min_time, || {
            plan.forward_with_stack(black_box(&mut buf), MemStack::new(&mut mem))
                .unwrap();
        });
        let mf_fur = mflops_complex(n, us_fur);

        let mut split_mem = MemBuffer::new(plan.split_scratch_req());
        let mut re_split: Vec<f32> = input.iter().map(|z| z.re).collect();
        let mut im_split: Vec<f32> = input.iter().map(|z| z.im).collect();
        let us_split = measure_us(min_time, || {
            plan.forward_split_with_stack(
                black_box(&mut re_split),
                black_box(&mut im_split),
                MemStack::new(&mut split_mem),
            )
            .unwrap();
        });
        let mf_split = mflops_complex(n, us_split);

        #[cfg(has_fftw3)]
        let (us_fm, mf_fm) = {
            let pm = backends::fftw3::Plan1DF32::new_in_place(n, backends::fftw3::FFTW_MEASURE);
            let mut b = input.clone();
            let us = measure_us(min_time, || pm.execute_in_place(black_box(&mut b)));
            (us, mflops_complex(n, us))
        };
        #[cfg(not(has_fftw3))]
        let (us_fm, mf_fm) = (f64::NAN, f64::NAN);

        #[cfg(has_pocketfft)]
        let (us_pf, mf_pf) = {
            let mut out_pf = vec![Complex32::ZERO; n];
            let us = measure_us(min_time, || {
                backends::pocketfft::c2c_1d_f32(black_box(&input), black_box(&mut out_pf), 1);
            });
            (us, mflops_complex(n, us))
        };
        #[cfg(not(has_pocketfft))]
        let (us_pf, mf_pf) = (f64::NAN, f64::NAN);

        #[cfg(has_vdsp)]
        let vdsp_res = backends::vdsp::Dft1DF32::new(n).map(|plan| {
            let ir: Vec<f32> = input.iter().map(|z| z.re).collect();
            let ii: Vec<f32> = input.iter().map(|z| z.im).collect();
            let mut or = vec![0.0_f32; n];
            let mut oi = vec![0.0_f32; n];
            let us = measure_us(min_time, || {
                plan.execute_split(black_box(&ir), black_box(&ii), black_box(&mut or), black_box(&mut oi));
            });
            (us, mflops_complex(n, us))
        });
        #[cfg(not(has_vdsp))]
        let vdsp_res: Option<(f64, f64)> = None;

        let ratio = us_fm.is_finite().then_some(us_fm / us_fur);
        println!(
            "| {label:<12} | {} | {} | {} | {} | {} | {} |",
            fmt_cell(Some((us_fur, mf_fur))),
            fmt_cell(Some((us_split, mf_split))),
            fmt_cell(us_fm.is_finite().then_some((us_fm, mf_fm))),
            fmt_cell(us_pf.is_finite().then_some((us_pf, mf_pf))),
            fmt_cell(vdsp_res),
            ratio.map(|r| format!("{r:.2}x")).unwrap_or_else(|| "—".into()),
        );

        push_bench(out, "c2c-1d-f32", &label, "furrier-f32", us_fur, mf_fur, ratio);
        push_bench(
            out,
            "c2c-1d-f32",
            &label,
            "furrier-split-f32",
            us_split,
            mf_split,
            us_fm.is_finite().then_some(us_fm / us_split),
        );
        if us_fm.is_finite() {
            push_bench(out, "c2c-1d-f32", &label, "fftw3f-meas", us_fm, mf_fm, Some(1.0));
        }
        if us_pf.is_finite() {
            push_bench(out, "c2c-1d-f32", &label, "pocketfft-f32", us_pf, mf_pf, us_fm.is_finite().then_some(us_fm / us_pf));
        }
        if let Some((us_v, mf_v)) = vdsp_res {
            push_bench(out, "c2c-1d-f32", &label, "vdsp-f32", us_v, mf_v, us_fm.is_finite().then_some(us_fm / us_v));
        }
    }
    println!();
}

fn bench_1d_r2c_f64(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 5. Performance: 1D Real-to-Complex & IRFFT f64 (`mflops = 2.5 N log2(N) / us`)");
    println!(
        "| Problem | furrier-rfft (us / Mf) | furrier-irfft (us / Mf) | fftw3-r2c (us / Mf) | pocketfft-r2c (us / Mf) | vDSP-r2c (us / Mf) | furrier / fftw3 |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    let sizes: &[(&str, usize)] = match suite {
        Suite::Quick => &[("pow2", 256), ("pow2", 1024), ("pow2", 4096), ("smooth", 1000)],
        Suite::Standard | Suite::Full => &[
            ("pow2", 64),
            ("pow2", 256),
            ("pow2", 1024),
            ("pow2", 4096),
            ("pow2", 16384),
            ("pow2", 65536),
            ("smooth", 120),
            ("smooth", 1000),
            ("smooth", 4800),
            ("prime", 509),
        ],
    };

    for &(kind, n) in sizes {
        let label = format!("{kind}:{n}");
        let input = oracle::rand_real64(n, 0x3333_u64 ^ (n as u64));

        let plan = RfftPlan::<f64>::new(n).unwrap();
        let mut mem = MemBuffer::new(plan.forward_scratch_req().or(plan.inverse_scratch_req()));
        let mut spec = vec![Complex64::ZERO; plan.spectrum_len()];
        let us_fur = measure_us(min_time, || {
            plan.forward_with_stack(black_box(&input), black_box(&mut spec), MemStack::new(&mut mem))
                .unwrap();
        });
        let mf_fur = mflops_real(n, us_fur);

        let mut out_real = vec![0.0_f64; n];
        let us_ir = measure_us(min_time, || {
            plan.inverse_with_stack(black_box(&spec), black_box(&mut out_real), MemStack::new(&mut mem))
                .unwrap();
        });
        let mf_ir = mflops_real(n, us_ir);

        #[cfg(has_fftw3)]
        let (us_fm, mf_fm) = {
            let pm = backends::fftw3::PlanR2CF64::new(n, backends::fftw3::FFTW_MEASURE);
            let mut inp = input.clone();
            let mut out_c = vec![Complex64::ZERO; n / 2 + 1];
            let us = measure_us(min_time, || {
                pm.execute(black_box(&mut inp), black_box(&mut out_c));
            });
            (us, mflops_real(n, us))
        };
        #[cfg(not(has_fftw3))]
        let (us_fm, mf_fm) = (f64::NAN, f64::NAN);

        #[cfg(has_pocketfft)]
        let (us_pf, mf_pf) = {
            let mut out_c = vec![Complex64::ZERO; n / 2 + 1];
            let us = measure_us(min_time, || {
                backends::pocketfft::r2c_1d_f64(black_box(&input), black_box(&mut out_c), 1);
            });
            (us, mflops_real(n, us))
        };
        #[cfg(not(has_pocketfft))]
        let (us_pf, mf_pf) = (f64::NAN, f64::NAN);

        #[cfg(has_vdsp)]
        let vdsp_res = backends::vdsp::Rfft1DF64::new(n).map(|plan| {
            let half = n / 2;
            let ir: Vec<f64> = (0..half).map(|k| input[2 * k]).collect();
            let ii: Vec<f64> = (0..half).map(|k| input[2 * k + 1]).collect();
            let mut or = vec![0.0_f64; half];
            let mut oi = vec![0.0_f64; half];
            let us = measure_us(min_time, || {
                plan.execute_packed(black_box(&ir), black_box(&ii), black_box(&mut or), black_box(&mut oi));
            });
            (us, mflops_real(n, us))
        });
        #[cfg(not(has_vdsp))]
        let vdsp_res: Option<(f64, f64)> = None;

        let ratio = us_fm.is_finite().then_some(us_fm / us_fur);
        println!(
            "| {label:<12} | {} | {} | {} | {} | {} | {} |",
            fmt_cell(Some((us_fur, mf_fur))),
            fmt_cell(Some((us_ir, mf_ir))),
            fmt_cell(us_fm.is_finite().then_some((us_fm, mf_fm))),
            fmt_cell(us_pf.is_finite().then_some((us_pf, mf_pf))),
            fmt_cell(vdsp_res),
            ratio.map(|r| format!("{r:.2}x")).unwrap_or_else(|| "—".into()),
        );

        push_bench(out, "r2c-1d-f64", &label, "furrier-rfft", us_fur, mf_fur, ratio);
        push_bench(
            out,
            "c2r-1d-f64",
            &label,
            "furrier-irfft",
            us_ir,
            mf_ir,
            us_fm.is_finite().then_some(us_fm / us_ir),
        );
        if us_fm.is_finite() {
            push_bench(out, "r2c-1d-f64", &label, "fftw3-r2c", us_fm, mf_fm, Some(1.0));
        }
        if us_pf.is_finite() {
            push_bench(out, "r2c-1d-f64", &label, "pocketfft-r2c", us_pf, mf_pf, us_fm.is_finite().then_some(us_fm / us_pf));
        }
        if let Some((us_v, mf_v)) = vdsp_res {
            push_bench(out, "r2c-1d-f64", &label, "vdsp-r2c", us_v, mf_v, us_fm.is_finite().then_some(us_fm / us_v));
        }
    }
    println!();
}

fn bench_2d_c2c_f64(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 6. Performance: 2D Complex-to-Complex f64 (`mflops = 5 M N log2(M N) / us`)");
    println!(
        "| Grid | furrier-2d (us / Mf) | furrier-2d-par (us / Mf) | fftw3-2d-meas (us / Mf) | pocketfft-2d (us / Mf) | vDSP-2d (us / Mf) | furrier / fftw3 |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");

    let grids: &[(usize, usize)] = match suite {
        Suite::Quick => &[(32, 16), (64, 64), (256, 256)],
        Suite::Standard => &[
            (16, 8),
            (32, 16),
            (64, 32),
            (64, 64),
            (128, 128),
            (256, 256),
            (512, 512),
            (100, 60),
        ],
        Suite::Full => &[
            (16, 8),
            (32, 16),
            (64, 32),
            (64, 64),
            (128, 128),
            (256, 256),
            (512, 512),
            (1024, 1024),
            (100, 60),
        ],
    };

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();

    for &(rows, cols) in grids {
        let total = rows * cols;
        let label = format!("{rows}x{cols}");
        let input = oracle::rand_complex64(total, 0x4444_u64 ^ (total as u64));

        let plan = FftPlan2D::<f64>::new(rows, cols).unwrap();
        let mut mem = MemBuffer::new(plan.scratch_req());
        let mut buf = input.clone();
        let us_seq = measure_us(min_time, || {
            plan.forward_with_stack(black_box(&mut buf), MemStack::new(&mut mem))
                .unwrap();
        });
        let mf_seq = mflops_complex(total, us_seq);

        let mut buf_par = input.clone();
        let mut par_mem = MemBuffer::new(par_fft_2d_scratch_req(&plan));
        let us_par = measure_us(min_time, || {
            par_fft_2d_with_stack(
                sched,
                &plan,
                black_box(&mut buf_par),
                Direction::Forward,
                MemStack::new(&mut par_mem),
                opts.clone(),
            )
            .unwrap();
        });
        let mf_par = mflops_complex(total, us_par);

        #[cfg(has_fftw3)]
        let (us_fm, mf_fm) = {
            let pm = backends::fftw3::Plan2DF64::new_in_place(rows, cols, backends::fftw3::FFTW_MEASURE);
            let mut b = input.clone();
            let us = measure_us(min_time, || pm.execute_in_place(black_box(&mut b)));
            (us, mflops_complex(total, us))
        };
        #[cfg(not(has_fftw3))]
        let (us_fm, mf_fm) = (f64::NAN, f64::NAN);

        #[cfg(has_pocketfft)]
        let (us_pf, mf_pf) = {
            let mut out_c = vec![Complex64::ZERO; total];
            let us = measure_us(min_time, || {
                backends::pocketfft::c2c_2d_f64(rows, cols, black_box(&input), black_box(&mut out_c), 1);
            });
            (us, mflops_complex(total, us))
        };
        #[cfg(not(has_pocketfft))]
        let (us_pf, mf_pf) = (f64::NAN, f64::NAN);

        #[cfg(has_vdsp)]
        let vdsp_res = backends::vdsp::Fft2DF64::new(rows, cols).map(|plan| {
            let mut ir: Vec<f64> = input.iter().map(|z| z.re).collect();
            let mut ii: Vec<f64> = input.iter().map(|z| z.im).collect();
            let mut or = vec![0.0_f64; total];
            let mut oi = vec![0.0_f64; total];
            let us = measure_us(min_time, || {
                plan.execute_split(black_box(&mut ir), black_box(&mut ii), black_box(&mut or), black_box(&mut oi));
            });
            (us, mflops_complex(total, us))
        });
        #[cfg(not(has_vdsp))]
        let vdsp_res: Option<(f64, f64)> = None;

        let ratio = us_fm.is_finite().then_some(us_fm / us_seq);
        println!(
            "| {label:<10} | {} | {} | {} | {} | {} | {} |",
            fmt_cell(Some((us_seq, mf_seq))),
            fmt_cell(Some((us_par, mf_par))),
            fmt_cell(us_fm.is_finite().then_some((us_fm, mf_fm))),
            fmt_cell(us_pf.is_finite().then_some((us_pf, mf_pf))),
            fmt_cell(vdsp_res),
            ratio.map(|r| format!("{r:.2}x")).unwrap_or_else(|| "—".into()),
        );

        push_bench(out, "c2c-2d-f64", &label, "furrier-2d", us_seq, mf_seq, ratio);
        push_bench(out, "c2c-2d-f64", &label, "furrier-2d-par", us_par, mf_par, us_fm.is_finite().then_some(us_fm / us_par));
        if us_fm.is_finite() {
            push_bench(out, "c2c-2d-f64", &label, "fftw3-2d-meas", us_fm, mf_fm, Some(1.0));
        }
        if us_pf.is_finite() {
            push_bench(out, "c2c-2d-f64", &label, "pocketfft-2d", us_pf, mf_pf, us_fm.is_finite().then_some(us_fm / us_pf));
        }
        if let Some((us_v, mf_v)) = vdsp_res {
            push_bench(out, "c2c-2d-f64", &label, "vdsp-2d", us_v, mf_v, us_fm.is_finite().then_some(us_fm / us_v));
        }
    }
    println!();
}

fn bench_batched_c2c(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 7. Performance: Batched 1D Complex-to-Complex (CPU Parallel vs FFTW3 vs pocketfft vs Apple Metal)");
    println!(
        "| Batch | furrier-par f64 | fftw3-1t f64 | pocketfft-mt f64 | Metal FP32 (shared) | Metal DS ~48-bit (shared) |"
    );
    println!("|---|---:|---:|---:|---:|---:|");

    let batches: &[(usize, usize)] = match suite {
        Suite::Quick => &[(64, 1024), (256, 1024)],
        Suite::Standard => &[(64, 1024), (256, 1024), (256, 4096), (512, 2048)],
        Suite::Full => &[
            (64, 1024),
            (256, 1024),
            (256, 4096),
            (512, 2048),
            (1024, 4096),
        ],
    };

    let sched = WorkScheduler::global();
    let opts = DispatchOptions::interactive();

    for &(batch, n) in batches {
        let label = format!("{batch}x{n}");
        let total = batch * n;
        let input = oracle::rand_complex64(total, 0x5555_u64 ^ (total as u64));

        // furrier-parallel f64
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut buf_par = input.clone();
        let us_par = measure_us(min_time, || {
            par_fft_batch(
                sched,
                &plan,
                black_box(&mut buf_par),
                Direction::Forward,
                opts.clone(),
            )
            .unwrap();
        });
        let mf_par = mflops_batch(batch, n, us_par);

        #[cfg(has_fftw3)]
        let (us_fw, mf_fw) = {
            let pf = backends::fftw3::PlanBatchF64::new_in_place(batch, n, backends::fftw3::FFTW_MEASURE);
            let mut b = input.clone();
            let us = measure_us(min_time, || pf.execute_in_place(black_box(&mut b)));
            (us, mflops_batch(batch, n, us))
        };
        #[cfg(not(has_fftw3))]
        let (us_fw, mf_fw) = (f64::NAN, f64::NAN);

        #[cfg(has_pocketfft)]
        let (us_pm, mf_pm) = {
            let mut out_c = vec![Complex64::ZERO; total];
            let us = measure_us(min_time, || {
                backends::pocketfft::c2c_batch_f64(batch, n, black_box(&input), black_box(&mut out_c), 0);
            });
            (us, mflops_batch(batch, n, us))
        };
        #[cfg(not(has_pocketfft))]
        let (us_pm, mf_pm) = (f64::NAN, f64::NAN);

        let metal_f32 = MetalContext::global().map(|ctx| {
            let gpu = MetalFftPlan::<f32>::new(n).unwrap();
            let mut shared = ctx.alloc_shared::<[f32; 2]>(total).unwrap();
            let sb = gpu.scratch_bytes(batch);
            let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());
            let us = measure_us(min_time, || {
                gpu.process_shared(
                    &mut shared,
                    scratch.as_mut(),
                    batch,
                    Direction::Forward,
                    Normalization::Unnormalized,
                )
                .unwrap();
            });
            (us, mflops_batch(batch, n, us))
        });

        let metal_ds = MetalContext::global().map(|ctx| {
            let gpu = MetalFftPlan::<f64>::new(n).unwrap();
            let mut shared = ctx.alloc_shared::<[f32; 4]>(total).unwrap();
            let sb = gpu.scratch_bytes(batch);
            let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());
            let us = measure_us(min_time, || {
                gpu.process_shared(
                    &mut shared,
                    scratch.as_mut(),
                    batch,
                    Direction::Forward,
                    Normalization::Unnormalized,
                )
                .unwrap();
            });
            (us, mflops_batch(batch, n, us))
        });

        println!(
            "| {label:<10} | {} | {} | {} | {} | {} |",
            fmt_cell(Some((us_par, mf_par))),
            fmt_cell(us_fw.is_finite().then_some((us_fw, mf_fw))),
            fmt_cell(us_pm.is_finite().then_some((us_pm, mf_pm))),
            fmt_cell(metal_f32),
            fmt_cell(metal_ds),
        );

        push_bench(out, "c2c-batch", &label, "furrier-par-f64", us_par, mf_par, us_fw.is_finite().then_some(us_fw / us_par));
        if us_fw.is_finite() {
            push_bench(out, "c2c-batch", &label, "fftw3-1t-f64", us_fw, mf_fw, Some(1.0));
        }
        if us_pm.is_finite() {
            push_bench(out, "c2c-batch", &label, "pocketfft-mt-f64", us_pm, mf_pm, us_fw.is_finite().then_some(us_fw / us_pm));
        }
        if let Some((us_g, mf_g)) = metal_f32 {
            push_bench(out, "c2c-batch", &label, "furrier-metal-f32", us_g, mf_g, us_fw.is_finite().then_some(us_fw / us_g));
        }
        if let Some((us_d, mf_d)) = metal_ds {
            push_bench(out, "c2c-batch", &label, "furrier-metal-ds", us_d, mf_d, us_fw.is_finite().then_some(us_fw / us_d));
        }
    }
    println!();
}

fn bench_metal_shared_extra(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    println!("## 8. Performance: Metal Zero-Copy Shared 2D & Batched RFFT (FP32)");
    println!("| Kind | Problem | Metal Shared (us / Mf) |");
    println!("|---|---|---:|");

    let grids: &[(usize, usize)] = match suite {
        Suite::Quick => &[(256, 256)],
        Suite::Standard | Suite::Full => &[(256, 256), (512, 512)],
    };
    for &(rows, cols) in grids {
        let label = format!("{rows}x{cols}");
        let total = rows * cols;
        let gpu = MetalFftPlan2D::<f32>::new(rows, cols).unwrap();
        let mut shared = ctx.alloc_shared::<[f32; 2]>(total).unwrap();
        let sb = gpu.scratch_bytes(1);
        let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());
        let us = measure_us(min_time, || {
            gpu.process_shared(
                &mut shared,
                scratch.as_mut(),
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        });
        let mf = mflops_complex(total, us);
        println!("| metal-2d-f32 | {label:<10} | {} |", fmt_cell(Some((us, mf))));
        push_bench(out, "metal-2d-f32", &label, "furrier-metal-2d-shared", us, mf, None);
    }

    let rbatches: &[(usize, usize)] = match suite {
        Suite::Quick => &[(256, 1024)],
        Suite::Standard | Suite::Full => &[(256, 1024), (256, 4096)],
    };
    for &(batch, n) in rbatches {
        let label = format!("{batch}x{n}");
        let gpu = MetalRfftPlan::<f32>::new(n).unwrap();
        let mut real_work = ctx.alloc_shared::<f32>(batch * n).unwrap();
        let mut spec = ctx.alloc_shared::<[f32; 2]>(batch * gpu.spectrum_len()).unwrap();
        let sb = gpu.scratch_bytes(batch);
        let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());
        let us = measure_us(min_time, || {
            gpu.forward_shared(&mut real_work, &mut spec, scratch.as_mut(), batch)
                .unwrap();
        });
        let mf = 2.5 * (batch as f64) * (n as f64) * (n as f64).log2() / us;
        println!("| metal-rfft-f32 | {label:<10} | {} |", fmt_cell(Some((us, mf))));
        push_bench(out, "metal-rfft-f32", &label, "furrier-metal-rfft-shared", us, mf, None);
    }

    // Metal 3D C2C FP32 (64x64x64)
    {
        let (d0, d1, d2) = (64usize, 64usize, 64usize);
        let total = d0 * d1 * d2;
        let gpu3 = MetalFftPlan3D::<f32>::new(d0, d1, d2).unwrap();
        let mut shared = ctx.alloc_shared::<[f32; 2]>(total).unwrap();
        let sb = gpu3.scratch_bytes(1);
        let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());
        let us = measure_us(min_time, || {
            gpu3.process_shared(
                &mut shared,
                scratch.as_mut(),
                1,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
        });
        let mf = mflops_complex(total, us);
        println!("| metal-3d-f32 | {:<10} | {} |", "64x64x64", fmt_cell(Some((us, mf))));
        push_bench(out, "metal-3d-f32", "64x64x64", "furrier-metal-3d-shared", us, mf, None);
    }

    // Metal Batched 1D DCT-II (256x1024) and 2D DCT-II (256x256) FP32
    {
        let (batch, n) = (256usize, 1024usize);
        let dct = MetalDctPlan::<f32>::new(n, DctType::Type2, DctNorm::Ortho).unwrap();
        let inp = ctx.alloc_shared::<f32>(batch * n).unwrap();
        let mut out_b = ctx.alloc_shared::<f32>(batch * n).unwrap();
        let mut scr = ctx.alloc_shared_bytes(dct.scratch_bytes(batch)).unwrap();
        let us = measure_us(min_time, || {
            dct.process_shared(&inp, &mut out_b, &mut scr, batch).unwrap();
        });
        let mf = 2.5 * (batch as f64) * (n as f64) * (n as f64).log2() / us;
        println!("| metal-dct2-f32 | {:<10} | {} |", "256x1024", fmt_cell(Some((us, mf))));
        push_bench(out, "metal-dct2-f32", "256x1024", "furrier-metal-dct-shared", us, mf, None);
    }

    {
        let (rows, cols) = (256usize, 256usize);
        let total = rows * cols;
        let dct2d = MetalDctPlan2D::<f32>::new(rows, cols, DctType::Type2, DctNorm::Ortho).unwrap();
        let inp = ctx.alloc_shared::<f32>(total).unwrap();
        let mut out_b = ctx.alloc_shared::<f32>(total).unwrap();
        let mut scr = ctx.alloc_shared_bytes(dct2d.scratch_bytes(1)).unwrap();
        let us = measure_us(min_time, || {
            dct2d.process_shared(&inp, &mut out_b, &mut scr, 1).unwrap();
        });
        let mf = 2.5 * (total as f64) * (total as f64).log2() / us;
        println!("| metal-dct2d-f32 | {:<10} | {} |", "256x256", fmt_cell(Some((us, mf))));
        push_bench(out, "metal-dct2d-f32", "256x256", "furrier-metal-dct2d-shared", us, mf, None);
    }

    // Metal Batched Convolver (256x4096 with 256-tap kernel)
    {
        let (batch, sig_len, ker_len) = (256usize, 4096usize, 256usize);
        let kernel = vec![0.01_f32; ker_len];
        let conv = MetalConvolver::<f32>::new(sig_len, &kernel).unwrap();
        let nfft = conv.nfft();
        let mut io = ctx.alloc_shared::<f32>(batch * nfft).unwrap();
        let mut scr = ctx.alloc_shared_bytes(conv.scratch_bytes(batch)).unwrap();
        let us = measure_us(min_time, || {
            conv.convolve_shared(&mut io, &mut scr, batch).unwrap();
        });
        let mf = 5.0 * (batch as f64) * (nfft as f64) * (nfft as f64).log2() / us;
        println!("| metal-conv-f32 | {:<10} | {} |", "256x4096", fmt_cell(Some((us, mf))));
        push_bench(out, "metal-conv-f32", "256x4096", "furrier-metal-conv-shared", us, mf, None);
    }

    // Metal STFT & Welch PSD (262,144 samples, window=1024)
    {
        let sig_len = 262_144usize;
        let win = WindowCoefficients::<f32>::generate(Window::Hann, 1024, WindowSymmetry::Periodic)
            .unwrap();
        let sig = ctx.alloc_shared::<f32>(sig_len).unwrap();

        let stft = MetalStftPlan::<f32>::new(win.as_slice(), 256, 1024, true).unwrap();
        let nf = stft.frame_count(sig_len);
        let mut stft_out = ctx.alloc_shared::<[f32; 2]>(nf * stft.freq_bins()).unwrap();
        let mut stft_scr = ctx.alloc_shared_bytes(stft.scratch_bytes(sig_len, 1)).unwrap();
        let us_s = measure_us(min_time, || {
            stft.stft_shared(&sig, &mut stft_out, &mut stft_scr, sig_len, 1)
                .unwrap();
        });
        let mf_s = 2.5 * (nf as f64) * 1024.0 * 10.0 / us_s;
        println!("| metal-stft-f32 | {:<10} | {} |", "262k/1024", fmt_cell(Some((us_s, mf_s))));
        push_bench(out, "metal-stft-f32", "262k/1024", "furrier-metal-stft-shared", us_s, mf_s, None);

        let welch = MetalWelchPlan::<f32>::new(win.as_slice(), 512, 1024, true, true).unwrap();
        let nseg = welch.segment_count(sig_len);
        let mut w_out = ctx.alloc_shared::<f32>(welch.bins()).unwrap();
        let mut w_scr = ctx.alloc_shared_bytes(welch.scratch_bytes(sig_len, 1)).unwrap();
        let us_w = measure_us(min_time, || {
            welch
                .psd_shared(&sig, &mut w_out, &mut w_scr, sig_len, 1, 48_000.0, true)
                .unwrap();
        });
        let mf_w = 2.5 * (nseg as f64) * 1024.0 * 10.0 / us_w;
        println!("| metal-welch-f32 | {:<10} | {} |", "262k/1024", fmt_cell(Some((us_w, mf_w))));
        push_bench(out, "metal-welch-f32", "262k/1024", "furrier-metal-welch-shared", us_w, mf_w, None);
    }

    // MetalFftGraph fused 2-op (Forward + Inverse Normalized) in 1 command buffer vs 2 separate
    {
        let (batch, n) = (256usize, 1024usize);
        let plan = MetalFftPlan::<f32>::new(n).unwrap();
        let mut shared = ctx.alloc_shared::<[f32; 2]>(batch * n).unwrap();
        let sb = plan.scratch_bytes(batch);
        let mut scratch = (sb > 0).then(|| ctx.alloc_shared_bytes(sb).unwrap());

        let us_sep = measure_us(min_time, || {
            plan.process_shared(
                &mut shared,
                scratch.as_mut(),
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
            )
            .unwrap();
            plan.process_shared(
                &mut shared,
                scratch.as_mut(),
                batch,
                Direction::Inverse,
                Normalization::Normalized,
            )
            .unwrap();
        });
        let mf_sep = 2.0 * mflops_batch(batch, n, us_sep);

        let mut graph = MetalFftGraph::with_context(ctx);
        plan.encode_shared(
            &shared,
            scratch.as_ref(),
            batch,
            Direction::Forward,
            Normalization::Unnormalized,
            &mut graph,
        )
        .unwrap();
        plan.encode_shared(
            &shared,
            scratch.as_ref(),
            batch,
            Direction::Inverse,
            Normalization::Normalized,
            &mut graph,
        )
        .unwrap();

        let us_graph = measure_us(min_time, || {
            // SAFETY: No CPU slices borrow `shared` or `scratch` during GPU execution.
            unsafe { graph.execute().unwrap() };
        });
        let mf_graph = 2.0 * mflops_batch(batch, n, us_graph);

        println!(
            "| metal-2op-sep   | {:<10} | {} |",
            "256x1024",
            fmt_cell(Some((us_sep, mf_sep)))
        );
        println!(
            "| metal-graph-f32 | {:<10} | {} |",
            "256x1024",
            fmt_cell(Some((us_graph, mf_graph)))
        );
        push_bench(out, "metal-graph-f32", "256x1024-sep", "furrier-metal-2op-sep", us_sep, mf_sep, None);
        push_bench(out, "metal-graph-f32", "256x1024-fused", "furrier-metal-graph", us_graph, mf_graph, Some(us_sep / us_graph));
    }

    // Metal GPU Harmonic Balance Torus (2-tone & 3-tone batched in ~48-bit DS)
    {
        let batch = 64usize;
        let t2 = MetalTorusPlan::<f64>::two_tone(
            1.0e9,
            7,
            1.07e9,
            5,
            MetalTorusTruncation::Box,
            2,
        )
        .unwrap();
        let spec_buf = ctx.alloc_shared::<[f32; 4]>(batch * t2.num_tones()).unwrap();
        let real_buf = ctx.alloc_shared::<[f32; 2]>(batch * t2.num_samples()).unwrap();
        let spec_out = ctx.alloc_shared::<[f32; 4]>(batch * t2.num_tones()).unwrap();
        let scratch = ctx.alloc_shared_bytes(t2.scratch_bytes(batch)).unwrap();

        let mut graph = MetalFftGraph::with_context(ctx);
        t2.encode_ifft_shared(&spec_buf, &real_buf, &scratch, batch, &mut graph)
            .unwrap();
        t2.encode_fft_shared(&real_buf, &spec_out, &scratch, batch, &mut graph)
            .unwrap();
        let us_t2 = measure_us(min_time, || {
            // SAFETY: No CPU slices borrow these shared buffers during GPU execution.
            unsafe { graph.execute().unwrap() };
        });
        let mf_t2 = 2.0 * 2.5 * (batch as f64) * (t2.num_samples() as f64) * (t2.num_samples() as f64).log2() / us_t2;
        let label2 = format!("64x{}x{}", t2.grid_shape().0, t2.grid_shape().1);
        println!(
            "| metal-torus2-ds | {label2:<10} | {} |",
            fmt_cell(Some((us_t2, mf_t2)))
        );
        push_bench(out, "metal-torus2-ds", &label2, "furrier-metal-torus2d-ds", us_t2, mf_t2, None);

        let t3 = MetalTorusPlanNd::<f64>::new(
            &[1.0e9, 1.13e9, 1.17e9],
            &[5, 3, 3],
            MetalTorusTruncation::Diamond,
            2,
        )
        .unwrap();
        let spec3_buf = ctx.alloc_shared::<[f32; 4]>(batch * t3.num_tones()).unwrap();
        let real3_buf = ctx.alloc_shared::<[f32; 2]>(batch * t3.num_samples()).unwrap();
        let spec3_out = ctx.alloc_shared::<[f32; 4]>(batch * t3.num_tones()).unwrap();
        let scratch3 = ctx.alloc_shared_bytes(t3.scratch_bytes(batch)).unwrap();

        let mut graph3 = MetalFftGraph::with_context(ctx);
        t3.encode_ifft_shared(&spec3_buf, &real3_buf, &scratch3, batch, &mut graph3)
            .unwrap();
        t3.encode_fft_shared(&real3_buf, &spec3_out, &scratch3, batch, &mut graph3)
            .unwrap();
        let us_t3 = measure_us(min_time, || {
            // SAFETY: No CPU slices borrow these shared buffers during GPU execution.
            unsafe { graph3.execute().unwrap() };
        });
        let mf_t3 = 2.0 * 2.5 * (batch as f64) * (t3.num_samples() as f64) * (t3.num_samples() as f64).log2() / us_t3;
        let gs = t3.grid_shape();
        let label3 = format!("64x{}x{}x{}", gs[0], gs[1], gs[2]);
        println!(
            "| metal-torus3-ds | {label3:<10} | {} |",
            fmt_cell(Some((us_t3, mf_t3)))
        );
        push_bench(out, "metal-torus3-ds", &label3, "furrier-metal-torus3d-ds", us_t3, mf_t3, None);
    }
    println!();
}

fn bench_nufft_1d(suite: Suite, min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 9. Performance: 1D NUFFT Types 1, 2, and 3 (f64)");
    println!("| Variant | Problem | Tolerance | Latency (us) | Throughput (Mpts/s) |");
    println!("|---|---|---:|---:|---:|");

    let cases: &[(usize, usize, f64)] = match suite {
        Suite::Quick => &[(1024, 4096, 1e-6), (1024, 4096, 1e-12)],
        Suite::Standard | Suite::Full => &[
            (1024, 10_000, 1e-6),
            (1024, 10_000, 1e-9),
            (1024, 10_000, 1e-12),
        ],
    };

    for &(n_modes, n_pts, tol) in cases {
        let x: Vec<f64> = (0..n_pts)
            .map(|i| -std::f64::consts::PI + std::f64::consts::TAU * (((i * 2654435761) & 0xFFFF) as f64) / 65536.0)
            .collect();
        let strengths = oracle::rand_complex64(n_pts, 0x9999_u64 ^ (n_pts as u64));
        let modes_in = oracle::rand_complex64(n_modes, 0x8888_u64 ^ (n_modes as u64));

        let plan = NufftPlan1D::<f64>::new(n_modes, NufftOptions::new(tol)).unwrap();
        let mut ws = FftWorkspace::new();
        let mut out_modes = vec![Complex64::ZERO; n_modes];
        let mut out_pts = vec![Complex64::ZERO; n_pts];

        let us_t1 = measure_us(min_time, || {
            plan.type1_with(
                black_box(&x),
                black_box(&strengths),
                black_box(&mut out_modes),
                Direction::Forward,
                &mut ws,
            )
            .unwrap();
        });
        let mpts_t1 = (n_pts as f64) / us_t1;
        let label = format!("M={n_pts},N={n_modes}");
        println!("| nufft1d1 | {label:<14} | {tol:.0e} | {us_t1:10.2} | {mpts_t1:10.2} |");
        push_bench(out, "nufft-1d-f64", &format!("t1:{label}:{tol:.0e}"), "furrier-nufft", us_t1, mpts_t1, None);

        let us_t2 = measure_us(min_time, || {
            plan.type2_with(
                black_box(&x),
                black_box(&modes_in),
                black_box(&mut out_pts),
                Direction::Inverse,
                &mut ws,
            )
            .unwrap();
        });
        let mpts_t2 = (n_pts as f64) / us_t2;
        println!("| nufft1d2 | {label:<14} | {tol:.0e} | {us_t2:10.2} | {mpts_t2:10.2} |");
        push_bench(out, "nufft-1d-f64", &format!("t2:{label}:{tol:.0e}"), "furrier-nufft", us_t2, mpts_t2, None);
    }

    // Type 3
    let m3 = 1024usize;
    let x3: Vec<f64> = (0..m3).map(|i| -5.0 + 10.0 * (i as f64) / (m3 as f64)).collect();
    let s3: Vec<f64> = (0..m3).map(|i| -12.0 + 24.0 * ((i as f64) / (m3 as f64)).powi(2)).collect();
    let c3 = oracle::rand_complex64(m3, 0x7777_u64);
    let us_t3 = measure_us(min_time, || {
        let res = nufft1d3(black_box(&x3), black_box(&c3), black_box(&s3), Direction::Forward, 1e-9).unwrap();
        black_box(res);
    });
    let mpts_t3 = (m3 as f64) / us_t3;
    println!("| nufft1d3 | {:<14} | 1e-9 | {us_t3:10.2} | {mpts_t3:10.2} |", "M=1024,K=1024");
    push_bench(out, "nufft-1d-f64", "t3:M=1024,K=1024:1e-9", "furrier-nufft", us_t3, mpts_t3, None);
    println!();
}

fn bench_phase34_apple_silicon(min_time: Duration, out: &mut Vec<BenchRow>) {
    println!("## 10. Performance: Phase-3/4 Metal FP16 SRAM, Metal APFT, FRF & Sparse CQT");
    println!("| Kind | Problem | Latency / Rate |");
    println!("|---|---|---:|");

    if let Some(ctx) = MetalContext::global() {
        for &(batch, n) in &[(256usize, 4096usize), (256, 8192)] {
            let plan = MetalFftPlanF16::with_context(ctx, n).unwrap();
            let shared = ctx.alloc_shared::<u32>(batch * n).unwrap();
            let mut graph = MetalFftGraph::with_context(ctx);
            plan.encode_shared(
                &shared,
                batch,
                Direction::Forward,
                Normalization::Unnormalized,
                &mut graph,
            )
            .unwrap();
            let us = measure_us(min_time, || {
                // SAFETY: No CPU slices borrow `shared` during GPU execution.
                unsafe { graph.execute().unwrap() };
            });
            let mf = mflops_batch(batch, n, us);
            let label = format!("{batch}x{n}");
            println!("| metal-fft-f16 | {label:<14} | {} |", fmt_cell(Some((us, mf))));
            push_bench(out, "metal-fft-f16", &label, "furrier-metal-f16", us, mf, None);
        }

        for &(batch, n) in &[(256usize, 8192usize), (256, 16_384)] {
            let plan = MetalRfftPlanF16::with_context(ctx, n).unwrap();
            let real_in = ctx.alloc_shared::<u16>(batch * n).unwrap();
            let spec_out = ctx.alloc_shared::<u32>(batch * plan.spectrum_len()).unwrap();
            let mut graph = MetalFftGraph::with_context(ctx);
            plan.encode_forward_shared(&real_in, &spec_out, batch, &mut graph)
                .unwrap();
            let us = measure_us(min_time, || {
                // SAFETY: No CPU slices borrow `real_in` or `spec_out` during GPU execution.
                unsafe { graph.execute().unwrap() };
            });
            let mf = 2.5 * (batch as f64) * (n as f64) * (n as f64).log2() / us;
            let label = format!("{batch}x{n}");
            println!("| metal-rfft-f16 | {label:<14} | {} |", fmt_cell(Some((us, mf))));
            push_bench(out, "metal-rfft-f16", &label, "furrier-metal-rfft-f16", us, mf, None);
        }

        let cfg_a = ApftConfig::new(
            vec![1.0e9, 1.137e9, 1.1493e9],
            vec![4, 3, 2],
            ApftTruncation::Diamond,
        );
        let cpu_apft = ApftPlan::new(cfg_a).unwrap();
        let batch = 64usize;

        let apft_f32 = MetalApftPlan::<f32>::with_context(
            ctx,
            cpu_apft.num_tones(),
            cpu_apft.num_samples(),
            cpu_apft.inverse_matrix(),
            cpu_apft.forward_matrix(),
        )
        .unwrap();
        let spec32 = ctx.alloc_shared::<[f32; 2]>(batch * apft_f32.num_tones()).unwrap();
        let mut samp32 = ctx.alloc_shared::<f32>(batch * apft_f32.num_samples()).unwrap();
        let us_a32 = measure_us(min_time, || {
            apft_f32.freq_to_time_shared(&spec32, &mut samp32, batch).unwrap();
        });
        let label_a = format!("64x{}t/{}s", apft_f32.num_tones(), apft_f32.num_samples());
        println!("| metal-apft-f32 | {label_a:<14} | {us_a32:7.2} us |");
        push_bench(out, "metal-apft-f32", &label_a, "furrier-metal-apft-f32", us_a32, 0.0, None);

        let apft_ds = MetalApftPlan::<f64>::with_context(
            ctx,
            cpu_apft.num_tones(),
            cpu_apft.num_samples(),
            cpu_apft.inverse_matrix(),
            cpu_apft.forward_matrix(),
        )
        .unwrap();
        let spec64 = ctx.alloc_shared::<[f32; 4]>(batch * apft_ds.num_tones()).unwrap();
        let mut samp64 = ctx.alloc_shared::<[f32; 2]>(batch * apft_ds.num_samples()).unwrap();
        let us_a64 = measure_us(min_time, || {
            apft_ds.freq_to_time_shared(&spec64, &mut samp64, batch).unwrap();
        });
        println!("| metal-apft-ds  | {label_a:<14} | {us_a64:7.2} us |");
        push_bench(out, "metal-apft-ds", &label_a, "furrier-metal-apft-ds", us_a64, 0.0, None);
    }

    // Zero-alloc FRF (H1/H2/Hv) on 65,536-sample dual-channel stream
    {
        let n = 65_536usize;
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13 + 0.4).sin()).collect();
        let plan = FrfPlan::<f64>::new(FrfOptions::new(512)).unwrap();
        let bins = plan.bins();
        let mut h1 = vec![Complex64::ZERO; bins];
        let mut h2 = vec![Complex64::ZERO; bins];
        let mut hv = vec![Complex64::ZERO; bins];
        let mut coh = vec![0.0_f64; bins];
        let mut ws = FftWorkspace::new();

        let us = measure_us(min_time, || {
            let _ = plan
                .estimate_into_with(
                    black_box(&x),
                    black_box(&y),
                    48_000.0,
                    &mut h1,
                    &mut h2,
                    &mut hv,
                    &mut coh,
                    &mut ws,
                )
                .unwrap();
        });
        let msps = (n as f64) / us;
        println!("| frf-h1-h2-hv   | {:<14} | {us:7.2} us ({msps:.1} Ms/s) |", "65k/seg512");
        push_bench(out, "frf-f64", "65k/seg512", "furrier-frf", us, msps, None);
    }

    // Zero-alloc Sparse-Kernel CQT (4 octaves, 96 bins, 32,768 samples, hop 128)
    {
        let n = 32_768usize;
        let sig: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).cos()).collect();
        let plan = CqtPlan::<f64>::new(CqtOptions::new(32_768.0, 256.0, 24, 96, 128)).unwrap();
        let nf = plan.frame_count(n);
        let mut out_cqt = vec![Complex64::ZERO; nf * plan.num_bins()];
        let mut ws = FftWorkspace::new();

        let us = measure_us(min_time, || {
            let _ = plan.cqt_into_with(black_box(&sig), &mut out_cqt, &mut ws).unwrap();
        });
        let kfps = (nf as f64) * 1e3 / us;
        println!("| cqt-sparse     | {:<14} | {us:7.2} us ({kfps:.1} kfr/s) |", "32k/96b/h128");
        push_bench(out, "cqt-f64", "32k/96b/h128", "furrier-cqt", us, kfps, None);
    }
    println!();
}

fn fmt_cell(val: Option<(f64, f64)>) -> String {
    match val {
        Some((us, mf)) => format!("{us:7.2} / {mf:7.0}"),
        None => "—".into(),
    }
}

fn push_bench(
    out: &mut Vec<BenchRow>,
    category: &str,
    problem: &str,
    backend: &str,
    median_us: f64,
    mflops: f64,
    ratio_vs_fftw: Option<f64>,
) {
    out.push(BenchRow {
        category: category.into(),
        problem: problem.into(),
        backend: backend.into(),
        median_us,
        mflops,
        ratio_vs_fftw,
    });
}

fn write_csv(path: &str, report: &FullReport) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    writeln!(f, "section,category,problem,backend,metric_a,metric_b,metric_c")?;
    for a in &report.accuracy {
        writeln!(
            f,
            "accuracy,{},{},{},{:.6e},{:.6e},{}",
            a.category,
            a.problem,
            a.backend,
            a.rel_l2,
            a.rel_linf,
            a.ergun_shift_l2
                .map(|v| format!("{v:.6e}"))
                .unwrap_or_default(),
        )?;
    }
    for b in &report.benchmarks {
        writeln!(
            f,
            "bench,{},{},{},{:.4},{:.2},{}",
            b.category,
            b.problem,
            b.backend,
            b.median_us,
            b.mflops,
            b.ratio_vs_fftw
                .map(|v| format!("{v:.4}"))
                .unwrap_or_default(),
        )?;
    }
    Ok(())
}
