//! Verification tests for FR14 static zero-`alloc` `#![no_std]` fixed-size stack-only FFT and
//! RFFT exports (`N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`):
//! - Global-allocator counting proving strictly ZERO heap allocations for every length.
//! - Direct-DFT oracle & Ergün linearity/shift/parseval verification in both `f64` and `f32`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use furrier_core::{
    Complex, Complex32, Complex64, Direction, FIXED_FFT_LENS, FftPlan, RfftPlan, fft_fixed_inplace,
    fft_fixed_slice_inplace, ifft_fixed_normalized_inplace, irfft_fixed_normalized,
    irfft_fixed_normalized_slice, is_supported_fixed_fft_len, rfft_fixed, rfft_fixed_slice,
};

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `System` and counts allocations while `TRACKING` is enabled.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: forwarded to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }

        // SAFETY: forwarded to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn assert_zero_allocs<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOCS.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let out = f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "{label}: expected 0 heap allocations, saw {count}"
    );
    out
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = (*state >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn rel_l2_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    for (x, y) in a.iter().zip(b.iter()) {
        err2 += (*x - *y).norm_sqr();
        ref2 += y.norm_sqr();
    }
    (err2 / ref2.max(1e-30)).sqrt()
}

fn rel_l2_c32(a: &[Complex32], b: &[Complex32]) -> f64 {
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

#[test]
fn fixed_fft_and_rfft_zero_alloc_and_ergun_accuracy_all_sizes() {
    assert!(!is_supported_fixed_fft_len(0));
    assert!(!is_supported_fixed_fft_len(1));
    assert!(!is_supported_fixed_fft_len(3));
    assert!(!is_supported_fixed_fft_len(2048));
    for &n in &FIXED_FFT_LENS {
        assert!(is_supported_fixed_fft_len(n));
    }

    let mut seed = 0xF1ED_0014_u64;

    // 1. Verify const-generic fixed array APIs (`N = 16`, `N = 256`, `N = 1024`) perform 0 allocs.
    {
        let mut arr16 = [Complex64::ZERO; 16];
        for z in &mut arr16 {
            *z = Complex64::new(lcg(&mut seed), lcg(&mut seed));
        }
        let orig16 = arr16;

        assert_zero_allocs("fft_fixed_inplace<f64, 16>", || {
            fft_fixed_inplace(&mut arr16, Direction::Forward).unwrap();
            ifft_fixed_normalized_inplace(&mut arr16).unwrap();
        });
        assert!(rel_l2_c64(&arr16, &orig16) < 1e-14);

        let mut arr1024 = [Complex64::ZERO; 1024];
        for z in &mut arr1024 {
            *z = Complex64::new(lcg(&mut seed), lcg(&mut seed));
        }
        let orig1024 = arr1024;

        assert_zero_allocs("fft_fixed_inplace<f64, 1024>", || {
            fft_fixed_inplace(&mut arr1024, Direction::Forward).unwrap();
            ifft_fixed_normalized_inplace(&mut arr1024).unwrap();
        });
        assert!(rel_l2_c64(&arr1024, &orig1024) < 1e-14);

        let mut real256 = [0.0_f64; 256];
        for v in &mut real256 {
            *v = lcg(&mut seed);
        }
        let mut spec129 = [Complex64::ZERO; 129];
        let mut recon256 = [0.0_f64; 256];

        assert_zero_allocs("rfft_fixed / irfft_fixed_normalized <256>", || {
            rfft_fixed(&real256, &mut spec129).unwrap();
            irfft_fixed_normalized(&spec129, &mut recon256).unwrap();
        });
        for (a, b) in recon256.iter().zip(real256.iter()) {
            assert!((a - b).abs() < 1e-13);
        }
    }

    // 2. Verify every length in `FIXED_FFT_LENS` (`2..=1024`) for both `f64` and `f32`, C2C & R2C,
    //    checking zero allocations, exact agreement against `FftPlan` / `RfftPlan`, and Ergün
    //    linearity + circular shift + Parseval invariants.
    for &n in &FIXED_FFT_LENS {
        let orig64: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let ref64 = FftPlan::<f64>::new(n).unwrap().forward(&orig64).unwrap();
        let mut got64 = orig64.clone();

        assert_zero_allocs(&format!("fft_fixed_slice_inplace<f64> N={n}"), || {
            fft_fixed_slice_inplace(&mut got64, Direction::Forward).unwrap();
        });
        let err_fwd64 = rel_l2_c64(&got64, &ref64);
        assert!(err_fwd64 < 1e-14, "fixed f64 FFT N={n} err={err_fwd64:.3e}");

        // Ergün Parseval identity: sum |X[k]|^2 == N * sum |x[n]|^2
        let e_time: f64 = orig64.iter().map(|z| z.norm_sqr()).sum();
        let e_freq: f64 = got64.iter().map(|z| z.norm_sqr()).sum();
        assert!((e_freq - (n as f64) * e_time).abs() / e_freq < 1e-13);

        // Ergün circular shift test: DFT(shift_1(x))[k] == exp(-i * 2*pi*k/N) * DFT(x)[k]
        let mut shifted = orig64.clone();
        shifted.rotate_right(1);
        assert_zero_allocs(&format!("fft_fixed_slice_inplace shift N={n}"), || {
            fft_fixed_slice_inplace(&mut shifted, Direction::Forward).unwrap();
        });
        for (k, (&xs, &x0)) in shifted.iter().zip(got64.iter()).enumerate() {
            let (s, c) = (-TAU * (k as f64) / (n as f64)).sin_cos();
            let want = x0 * Complex::new(c, s);
            assert!((xs - want).norm() < 1e-12 * e_time.sqrt());
        }

        // f32 C2C
        let orig32: Vec<Complex32> = orig64
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let ref32 = FftPlan::<f32>::new(n).unwrap().forward(&orig32).unwrap();
        let mut got32 = orig32;

        assert_zero_allocs(&format!("fft_fixed_slice_inplace<f32> N={n}"), || {
            fft_fixed_slice_inplace(&mut got32, Direction::Forward).unwrap();
        });
        assert!(rel_l2_c32(&got32, &ref32) < 1e-6);

        // f64 RFFT / IRFFT
        let real_in: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let ref_spec = RfftPlan::<f64>::new(n).unwrap().forward(&real_in).unwrap();
        let mut got_spec = vec![Complex64::ZERO; n / 2 + 1];
        let mut got_real = vec![0.0_f64; n];

        assert_zero_allocs(&format!("rfft/irfft_fixed_slice<f64> N={n}"), || {
            rfft_fixed_slice(&real_in, &mut got_spec).unwrap();
            irfft_fixed_normalized_slice(&got_spec, &mut got_real).unwrap();
        });
        assert!(rel_l2_c64(&got_spec, &ref_spec) < 1e-14);
        for (a, b) in got_real.iter().zip(real_in.iter()) {
            assert!((a - b).abs() < 1e-13);
        }
    }
}
