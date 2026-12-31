//! Integration tests for `cauldrun 0.4.0` `HardwareWisdom` threshold derivation and
//! zero-copy atomic `MmapDiskCache` (`CACHE_NS_FFT_WISDOM`) persistence with corruption recovery.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cauldrun_scheduler::{
    CACHE_NS_FFT_WISDOM, ChecksumVerifyMode, HARDWARE_WISDOM_SCHEMA_VERSION, HardwareWisdom,
    HostFingerprint, MmapCacheConfig, MmapDiskCache, WisdomStr, compute_cache_key,
    detect_host_fingerprint,
};
use furrier_core::{FftPlan, FftWisdom, GpuCrossoverHint, PlanEffort};
use furrier_parallel::{
    DEFAULT_FFT_WISDOM_PROFILE, FftExecutor, FftWisdomDiskCache, ParallelThresholds,
    SimdPreference, WorkScheduler, host_hardware_wisdom, host_parallel_thresholds,
    load_or_calibrate_parallel_thresholds, load_wisdom_from_mmap_cache, save_wisdom_to_mmap_cache,
};

static TEST_DIR_NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> PathBuf {
    let pid = std::process::id();
    let nonce = TEST_DIR_NONCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("furrier-parallel-{tag}-{pid}-{nonce}"))
}

fn synthetic_apple_uma_sme2_wisdom() -> HardwareWisdom {
    HardwareWisdom {
        fingerprint: HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("aarch64"),
            cpu_cores: 16,
            fast_cores: 12,
            l1d_bytes: 131_072,
            l2_bytes: 33_554_432,
            l3_slc_bytes: 67_108_864,
            has_sme2: true,
            has_avx512: false,
            gpu_name: WisdomStr::from_str_truncating("Apple M6 Max"),
            gpu_is_uma: true,
        },
        stream_triad_gbps: 420.0,
        l2_bandwidth_gbps: 1_200.0,
        slc_bandwidth_gbps: 650.0,
        l2_knee_bytes: 33_554_432,
        slc_knee_bytes: 67_108_864,
        scalar_gflops: 48.0,
        simd_peak_gflops: 260.0,
        matrix_peak_gflops: 1_200.0,
        dispatch_overhead_ns: 700,
        calibration_elapsed_ms: 85,
        par_min_grain_ns: 2_800,
        det_reduce_leaf_len: 1_024,
        gpu_crossover_flops: 3_200_000,
        gpu_crossover_bytes: 2_400_000,
        sparse_direct_to_supernodal_nnz: 16_384,
        cpu_gpu_split_ratio: 0.35,
        sustained_thermal_concurrency: 12,
    }
}

fn synthetic_zen5_discrete_avx512_wisdom() -> HardwareWisdom {
    HardwareWisdom {
        fingerprint: HostFingerprint {
            schema_version: HARDWARE_WISDOM_SCHEMA_VERSION,
            arch: WisdomStr::from_str_truncating("x86_64"),
            cpu_cores: 32,
            fast_cores: 32,
            l1d_bytes: 49_152,
            l2_bytes: 1_048_576,
            l3_slc_bytes: 67_108_864,
            has_sme2: false,
            has_avx512: true,
            gpu_name: WisdomStr::from_str_truncating("AMD Radeon RX 9070 XT"),
            gpu_is_uma: false,
        },
        stream_triad_gbps: 110.0,
        l2_bandwidth_gbps: 960.0,
        slc_bandwidth_gbps: 420.0,
        l2_knee_bytes: 1_048_576,
        slc_knee_bytes: 67_108_864,
        scalar_gflops: 56.0,
        simd_peak_gflops: 920.0,
        matrix_peak_gflops: 1_840.0,
        dispatch_overhead_ns: 1_150,
        calibration_elapsed_ms: 100,
        par_min_grain_ns: 4_600,
        det_reduce_leaf_len: 1_024,
        gpu_crossover_flops: 18_000_000,
        gpu_crossover_bytes: 16_777_216,
        sparse_direct_to_supernodal_nnz: 24_576,
        cpu_gpu_split_ratio: 0.25,
        sustained_thermal_concurrency: 16,
    }
}

#[test]
fn hardware_wisdom_derives_simd_preference_and_uma_vs_discrete_thresholds() {
    let uma_sme2 = synthetic_apple_uma_sme2_wisdom();
    let discrete_avx512 = synthetic_zen5_discrete_avx512_wisdom();

    let mut standard_cpu = uma_sme2;
    standard_cpu.fingerprint.has_sme2 = false;
    standard_cpu.fingerprint.has_avx512 = false;
    standard_cpu.matrix_peak_gflops = standard_cpu.simd_peak_gflops;

    let t_uma = ParallelThresholds::from_hardware_wisdom(&uma_sme2);
    let t_discrete = ParallelThresholds::from_hardware_wisdom(&discrete_avx512);
    let t_std = ParallelThresholds::from_hardware_wisdom(&standard_cpu);

    assert_eq!(t_uma.simd_preference, SimdPreference::Sme2);
    assert_eq!(t_discrete.simd_preference, SimdPreference::Avx512);
    assert_eq!(t_std.simd_preference, SimdPreference::StandardSimd);

    assert!(t_uma.gpu_is_uma);
    assert!(!t_discrete.gpu_is_uma);
    assert!(
        t_discrete.gpu_min_elements_f32 > t_uma.gpu_min_elements_f32,
        "discrete PCIe GPU crossover ({}) must strictly exceed UMA crossover ({})",
        t_discrete.gpu_min_elements_f32,
        t_uma.gpu_min_elements_f32
    );
    assert!(t_discrete.gpu_min_elements_f64 > t_uma.gpu_min_elements_f64);

    for t in [t_uma, t_discrete, t_std] {
        assert!(t.batch_1d_min >= 1_024);
        assert!(t.grid_nd_min >= t.batch_1d_min);
        assert!(t.single_1d_min >= t.grid_nd_min);
    }

    // Live host HardwareWisdom calibration & cached file round-trip.
    let live_hw = host_hardware_wisdom();
    let live_t = host_parallel_thresholds();

    assert!(live_hw.stream_triad_gbps > 0.0);
    assert!(live_hw.simd_peak_gflops > 0.0);
    assert_eq!(FftExecutor::hardware_wisdom(), live_hw);
    assert_eq!(FftExecutor::parallel_thresholds(), live_t);

    let dir = temp_test_dir("hw-wisdom");
    let path = dir.join("hw_wisdom.json");
    let sched = WorkScheduler::global();

    let (w1, t1, hit1) =
        load_or_calibrate_parallel_thresholds(sched, Some(&path), "Test UMA GPU", true);
    assert!(!hit1);
    assert!(t1.gpu_is_uma);

    let (w2, t2, hit2) =
        load_or_calibrate_parallel_thresholds(sched, Some(&path), "Test UMA GPU", true);
    assert!(hit2);
    assert_eq!(w2, w1);
    assert_eq!(t2, t1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mmap_disk_cache_fft_wisdom_roundtrip_and_corruption_recovery() {
    let dir = temp_test_dir("fft-wisdom-mmap");
    let _ = fs::remove_dir_all(&dir);

    let mut wisdom = FftWisdom::new();
    wisdom
        .measure_sizes::<f64>(&[64, 256], PlanEffort::Measure)
        .unwrap();
    wisdom.measure::<f32>(128, PlanEffort::Measure).unwrap();
    wisdom.set_gpu_crossover(GpuCrossoverHint {
        gpu_backend: "metal".into(),
        gpu_min_elements: 16_384,
        parallel_min_elements: 2_048,
    });

    let cfg = MmapCacheConfig::new(&dir)
        .with_quarantine_corrupt(true)
        .with_verify_mode(ChecksumVerifyMode::Always);
    let fp = detect_host_fingerprint("Test GPU", true);
    let disk_cache = FftWisdomDiskCache::open_with_fingerprint(cfg, fp).unwrap();

    // 1. Atomic save + zero-copy mmap load round-trip.
    let key_hash = disk_cache
        .save(DEFAULT_FFT_WISDOM_PROFILE, &wisdom)
        .unwrap();
    assert_ne!(key_hash, [0u8; 32]);

    let restored = disk_cache
        .load(DEFAULT_FFT_WISDOM_PROFILE)
        .unwrap()
        .expect("saved FftWisdom should hit MmapDiskCache");
    assert_eq!(restored, wisdom);

    let plan = FftPlan::<f64>::with_wisdom(256, &restored).unwrap();
    assert_eq!(plan.len(), 256);

    // 2. HostFingerprint isolation: different GPU/ISA misses cleanly.
    let mut other_fp = fp;
    other_fp.has_sme2 = !fp.has_sme2;
    let miss_other =
        load_wisdom_from_mmap_cache(disk_cache.cache(), DEFAULT_FFT_WISDOM_PROFILE, &other_fp)
            .unwrap();
    assert!(miss_other.is_none());

    // 3. On-disk byte-flip corruption recovery: MmapDiskCache quarantines corrupt entry -> Ok(None).
    let entry_path = disk_cache.entry_path(DEFAULT_FFT_WISDOM_PROFILE).unwrap();
    assert!(entry_path.exists());

    let mut raw = fs::read(&entry_path).unwrap();
    let last = raw.len() - 1;
    raw[last] ^= 0xFF;
    fs::write(&entry_path, &raw).unwrap();

    let after_flip = disk_cache.load(DEFAULT_FFT_WISDOM_PROFILE).unwrap();
    assert!(
        after_flip.is_none(),
        "corrupted .cdc entry must self-heal as Ok(None)"
    );
    assert!(!entry_path.exists());
    assert!(disk_cache.stats().corrupt_entries >= 1);

    let quarantined = fs::read_dir(dir.join("quarantine")).unwrap().count();
    assert!(quarantined >= 1);

    // Re-saving after corruption heals the cache cleanly.
    save_wisdom_to_mmap_cache(disk_cache.cache(), &wisdom, DEFAULT_FFT_WISDOM_PROFILE, &fp)
        .unwrap();
    assert_eq!(
        disk_cache
            .load(DEFAULT_FFT_WISDOM_PROFILE)
            .unwrap()
            .expect("re-saved wisdom should hit"),
        wisdom
    );

    // 4. Truncated on-disk file recovery.
    let entry_path = disk_cache.entry_path(DEFAULT_FFT_WISDOM_PROFILE).unwrap();
    fs::write(&entry_path, b"CLDCACHE-trunc").unwrap();
    assert!(
        disk_cache
            .load(DEFAULT_FFT_WISDOM_PROFILE)
            .unwrap()
            .is_none()
    );

    // 5. Valid-checksum semantically malformed JSON payload recovery.
    let bad_profile = "malformed-json";
    let bad_digest = compute_cache_key(bad_profile, &fp, *b"furrier-fft-wisdom-profile-v0001");
    let raw_cache: &MmapDiskCache = disk_cache.cache();
    raw_cache
        .put(CACHE_NS_FFT_WISDOM, &fp, bad_digest, b"{{not valid json!!")
        .unwrap();

    let recovered = disk_cache.load(bad_profile).unwrap();
    assert!(
        recovered.is_none(),
        "semantically corrupt JSON payload must evict and return Ok(None)"
    );
    assert!(
        raw_cache
            .get(CACHE_NS_FFT_WISDOM, &fp, bad_digest)
            .unwrap()
            .is_none(),
        "evicted malformed JSON entry must no longer exist in MmapDiskCache"
    );

    let _ = fs::remove_dir_all(&dir);
}
