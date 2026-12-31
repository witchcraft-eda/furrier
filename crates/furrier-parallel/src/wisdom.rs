//! Empirical [`HardwareWisdom`] threshold derivation and zero-copy atomic [`MmapDiskCache`]
//! persistence (`CACHE_NS_FFT_WISDOM`) for [`FftWisdom`].

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use cauldrun_scheduler::{
    CACHE_NS_FFT_WISDOM, HardwareWisdom, HostFingerprint, MmapCacheConfig, MmapCacheError,
    MmapCacheStats, MmapDiskCache, WorkScheduler, compute_cache_key, default_hardware_wisdom_path,
    detect_host_fingerprint, load_or_calibrate_hardware_wisdom,
    load_or_calibrate_hardware_wisdom_with_gpu,
};
use furrier_core::{FftError, FftWisdom};

/// Default profile key used when storing or loading [`FftWisdom`] in [`MmapDiskCache`].
pub const DEFAULT_FFT_WISDOM_PROFILE: &str = "default";

/// Fixed domain-separation seed for deriving SHA-256 profile key digests via
/// [`cauldrun_scheduler::compute_cache_key`].
const FFT_WISDOM_PROFILE_SEED: [u8; 32] = *b"furrier-fft-wisdom-profile-v0001";

/// Baseline single 1D FFT length fallback when calibration data is unavailable.
const DEFAULT_SINGLE_1D_MIN: usize = 65_536;

/// Baseline 1D batch element fallback when calibration data is unavailable.
const DEFAULT_BATCH_1D_MIN: usize = 2_048;

/// Baseline 2D/3D/ND grid element fallback when calibration data is unavailable.
const DEFAULT_GRID_ND_MIN: usize = 16_384;

/// Preferred CPU SIMD / matrix execution tier derived from calibrated [`HardwareWisdom`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SimdPreference {
    /// ARM Scalable Matrix Extension 2 (`has_sme2` with matrix throughput exceeding vector SIMD).
    Sme2,

    /// x86-64 AVX-512 wide SIMD (`has_avx512`).
    Avx512,

    /// Standard NEON / AVX2 / portable SIMD tier.
    #[default]
    StandardSimd,
}

/// Empirically derived CPU parallelism, SIMD preference, and UMA-vs-discrete GPU crossover
/// thresholds computed from a host's calibrated [`HardwareWisdom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelThresholds {
    /// Minimum single 1D FFT length to execute via multi-threaded 4-step / DIF-split / Bluestein.
    pub single_1d_min: usize,

    /// Minimum 1D batch element count (`batch * len`) to dispatch across worker lanes.
    pub batch_1d_min: usize,

    /// Minimum 2D/3D/ND grid element count to dispatch across worker lanes.
    pub grid_nd_min: usize,

    /// Preferred CPU SIMD / matrix execution tier on this host.
    pub simd_preference: SimdPreference,

    /// Recommended `f32` GPU offload crossover element count (`len * batch`).
    pub gpu_min_elements_f32: usize,

    /// Recommended `f64` GPU offload crossover element count (`len * batch`).
    pub gpu_min_elements_f64: usize,

    /// Whether the calibrated primary GPU shares coherent Unified Memory (`UMA`) with the CPU.
    pub gpu_is_uma: bool,
}

impl Default for ParallelThresholds {
    #[inline]
    fn default() -> Self {
        let gpu_is_uma = cfg!(target_vendor = "apple");

        Self {
            single_1d_min: DEFAULT_SINGLE_1D_MIN,
            batch_1d_min: DEFAULT_BATCH_1D_MIN,
            grid_nd_min: DEFAULT_GRID_ND_MIN,
            simd_preference: SimdPreference::StandardSimd,
            gpu_min_elements_f32: if gpu_is_uma { 16_384 } else { 65_536 },
            gpu_min_elements_f64: if gpu_is_uma { 65_536 } else { 131_072 },
            gpu_is_uma,
        }
    }
}

impl ParallelThresholds {
    /// Derive CPU parallel dispatch thresholds, SIMD/SME2/AVX-512 preference, and UMA vs.
    /// discrete GPU crossover thresholds empirically from calibrated [`HardwareWisdom`].
    #[must_use]
    pub fn from_hardware_wisdom(wisdom: &HardwareWisdom) -> Self {
        let fp = &wisdom.fingerprint;
        let triad_gbps = sanitize_positive(wisdom.stream_triad_gbps, 40.0);
        let simd_gflops = sanitize_positive(wisdom.simd_peak_gflops, 50.0);
        let matrix_gflops = sanitize_positive(wisdom.matrix_peak_gflops, simd_gflops);

        let simd_preference = if fp.has_sme2 && matrix_gflops > simd_gflops * 1.1 {
            SimdPreference::Sme2
        } else if fp.has_avx512 {
            SimdPreference::Avx512
        } else {
            SimdPreference::StandardSimd
        };

        let effective_cpu_gflops = match simd_preference {
            SimdPreference::Sme2 => simd_gflops.max(matrix_gflops * 0.5),
            SimdPreference::Avx512 => simd_gflops.max(matrix_gflops * 0.75),
            SimdPreference::StandardSimd => simd_gflops,
        };

        let fast_cores = fp.fast_cores.max(1) as f64;
        let core_gflops = (effective_cpu_gflops / fast_cores).max(1.0);
        let core_gbps = (triad_gbps / fast_cores.sqrt()).max(4.0);

        // Approximate per-element single-core time (ns) for complex FFT sweeps (~50 FLOP, ~32 B).
        let elem_ns = (50.0 / core_gflops).max(32.0 / core_gbps);
        let grain_ns = wisdom
            .par_min_grain_ns
            .max(wisdom.dispatch_overhead_ns.saturating_mul(4))
            .max(1_000) as f64;

        let raw_batch_1d = (grain_ns / elem_ns).round().clamp(1_024.0, 8_192.0) as usize;
        let batch_1d_min = round_up_multiple(raw_batch_1d, 256).clamp(1_024, 8_192);

        let raw_grid_nd = (grain_ns * 4.0 / elem_ns).round().clamp(4_096.0, 32_768.0) as usize;
        let grid_nd_min = round_up_multiple(raw_grid_nd, 1_024).clamp(4_096, 32_768);

        let raw_single_1d = (grain_ns * 12.0 / elem_ns)
            .round()
            .clamp(16_384.0, 65_536.0) as usize;
        let single_1d_min =
            round_up_multiple(raw_single_1d.max(grid_nd_min * 2), 4_096).clamp(16_384, 65_536);

        let isa_scale = (effective_cpu_gflops / simd_gflops).clamp(1.0, 2.0).sqrt();

        let (gpu_min_elements_f32, gpu_min_elements_f64) = if fp.gpu_is_uma {
            let bytes_term = if wisdom.gpu_crossover_bytes < u64::MAX {
                wisdom.gpu_crossover_bytes as f64
            } else {
                triad_gbps * 1e9 * 20e-6
            };
            let flops_term = if wisdom.gpu_crossover_flops < u64::MAX {
                wisdom.gpu_crossover_flops as f64
            } else {
                effective_cpu_gflops * 1e9 * 25e-6
            };

            let raw_f32 = ((bytes_term / 256.0).max(flops_term / 384.0) * isa_scale)
                .round()
                .clamp(4_096.0, 49_152.0) as usize;
            let f32_min = round_up_multiple(raw_f32, 1_024).clamp(4_096, 49_152);
            let f64_min = f32_min.saturating_mul(4).clamp(32_768, 262_144);

            (f32_min, f64_min)
        } else {
            let bytes_term = if wisdom.gpu_crossover_bytes < u64::MAX {
                wisdom.gpu_crossover_bytes as f64
            } else {
                triad_gbps * 1e9 * 200e-6
            };
            let flops_term = if wisdom.gpu_crossover_flops < u64::MAX {
                wisdom.gpu_crossover_flops as f64
            } else {
                effective_cpu_gflops * 1e9 * 150e-6
            };

            let raw_f32 = ((bytes_term / 128.0).max(flops_term / 256.0) * isa_scale)
                .round()
                .clamp(65_536.0, 524_288.0) as usize;
            let f32_min = round_up_multiple(raw_f32, 4_096).clamp(65_536, 524_288);
            let f64_min = f32_min.saturating_mul(2).clamp(131_072, 1_048_576);

            (f32_min, f64_min)
        };

        Self {
            single_1d_min,
            batch_1d_min,
            grid_nd_min,
            simd_preference,
            gpu_min_elements_f32,
            gpu_min_elements_f64,
            gpu_is_uma: fp.gpu_is_uma,
        }
    }
}

#[inline]
fn sanitize_positive(value: f64, fallback: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

#[inline]
const fn round_up_multiple(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }

    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value.saturating_add(align - rem)
    }
}

/// Load or calibrate the host's process-cached [`HardwareWisdom`] profile using
/// [`cauldrun_scheduler::load_or_calibrate_hardware_wisdom`] and
/// [`cauldrun_scheduler::default_hardware_wisdom_path`].
///
/// Subsequent calls return the cached static reference in nanoseconds with zero allocations.
#[must_use]
pub fn host_hardware_wisdom() -> &'static HardwareWisdom {
    static HOST_WISDOM: OnceLock<HardwareWisdom> = OnceLock::new();

    HOST_WISDOM.get_or_init(|| {
        #[cfg(miri)]
        {
            miri_baseline_wisdom()
        }

        #[cfg(not(miri))]
        {
            let sched = WorkScheduler::global();

            if let Some(path) = default_hardware_wisdom_path() {
                load_or_calibrate_hardware_wisdom(sched, &path).0
            } else {
                cauldrun_scheduler::calibrate_hardware_wisdom(sched)
            }
        }
    })
}

/// Load or calibrate [`HardwareWisdom`] with explicit primary GPU metadata (`gpu_name`,
/// `gpu_is_uma`) at `path` (falling back to [`default_hardware_wisdom_path`]) and derive the
/// corresponding [`ParallelThresholds`].
#[must_use]
pub fn load_or_calibrate_parallel_thresholds(
    scheduler: &WorkScheduler,
    path: Option<&Path>,
    gpu_name: &str,
    gpu_is_uma: bool,
) -> (HardwareWisdom, ParallelThresholds, bool) {
    #[cfg(miri)]
    {
        let _ = (scheduler, path, gpu_name, gpu_is_uma);
        let wisdom = miri_baseline_wisdom();
        let thresholds = ParallelThresholds::from_hardware_wisdom(&wisdom);
        return (wisdom, thresholds, false);
    }

    #[cfg(not(miri))]
    {
        let default_path = if path.is_none() {
            default_hardware_wisdom_path()
        } else {
            None
        };
        let resolved = path.or(default_path.as_deref());

        let (wisdom, hit) = if let Some(p) = resolved {
            load_or_calibrate_hardware_wisdom_with_gpu(scheduler, p, gpu_name, gpu_is_uma)
        } else {
            (
                cauldrun_scheduler::calibrate_hardware_wisdom_with_gpu(
                    scheduler, gpu_name, gpu_is_uma,
                ),
                false,
            )
        };

        let thresholds = ParallelThresholds::from_hardware_wisdom(&wisdom);
        (wisdom, thresholds, hit)
    }
}

/// Process-cached [`ParallelThresholds`] derived from [`host_hardware_wisdom`].
///
/// Immutable once initialized for the lifetime of the process so `*_scratch_req` and
/// `*_with_stack` always observe identical thresholds.
#[must_use]
#[inline]
pub fn host_parallel_thresholds() -> ParallelThresholds {
    static HOST_THRESHOLDS: OnceLock<ParallelThresholds> = OnceLock::new();

    *HOST_THRESHOLDS
        .get_or_init(|| ParallelThresholds::from_hardware_wisdom(host_hardware_wisdom()))
}

#[cfg(miri)]
fn miri_baseline_wisdom() -> HardwareWisdom {
    let fingerprint = detect_host_fingerprint("none", cfg!(target_vendor = "apple"));

    HardwareWisdom {
        fingerprint,
        stream_triad_gbps: 60.0,
        l2_bandwidth_gbps: 240.0,
        slc_bandwidth_gbps: 120.0,
        l2_knee_bytes: 4 * 1024 * 1024,
        slc_knee_bytes: 16 * 1024 * 1024,
        scalar_gflops: 16.0,
        simd_peak_gflops: 64.0,
        matrix_peak_gflops: 64.0,
        dispatch_overhead_ns: 1_500,
        calibration_elapsed_ms: 0,
        par_min_grain_ns: 6_000,
        det_reduce_leaf_len: 1_024,
        gpu_crossover_flops: u64::MAX,
        gpu_crossover_bytes: u64::MAX,
        sparse_direct_to_supernodal_nnz: 24_576,
        cpu_gpu_split_ratio: 1.0,
        sustained_thermal_concurrency: fingerprint.fast_cores.max(1),
    }
}

// ============================================================================
// Zero-Copy Atomic `MmapDiskCache` Persistence for `FftWisdom`
// ============================================================================

/// Errors returned by [`FftWisdomDiskCache`], [`save_wisdom_to_mmap_cache`], and
/// [`load_wisdom_from_mmap_cache`].
#[derive(Debug, thiserror::Error)]
pub enum WisdomCacheError {
    /// Underlying `cauldrun_scheduler::cache::MmapDiskCache` configuration, quota, or I/O error.
    #[error(transparent)]
    Cache(#[from] MmapCacheError),

    /// Invalid profile key or FFT wisdom error.
    #[error(transparent)]
    Fft(#[from] FftError),
}

fn derive_wisdom_key_digest(
    profile: &str,
    fingerprint: &HostFingerprint,
) -> Result<[u8; 32], WisdomCacheError> {
    if profile.is_empty() {
        return Err(FftError::InvalidParameter {
            message: "FFT wisdom cache profile key must be non-empty".into(),
        }
        .into());
    }

    Ok(compute_cache_key(
        profile,
        fingerprint,
        FFT_WISDOM_PROFILE_SEED,
    ))
}

/// Atomically persist `wisdom` into `cache` under [`CACHE_NS_FFT_WISDOM`] scoped to
/// `(fingerprint, profile)`, returning the derived 32-byte content-addressed cache key.
///
/// # Errors
///
/// Returns [`WisdomCacheError::Fft`] if `profile` is empty, or [`WisdomCacheError::Cache`] if
/// the underlying [`MmapDiskCache`] write or quota enforcement fails.
pub fn save_wisdom_to_mmap_cache(
    cache: &MmapDiskCache,
    wisdom: &FftWisdom,
    profile: &str,
    fingerprint: &HostFingerprint,
) -> Result<[u8; 32], WisdomCacheError> {
    let key_digest = derive_wisdom_key_digest(profile, fingerprint)?;
    let json = wisdom.export_json();

    let key_hash = cache.put(
        CACHE_NS_FFT_WISDOM,
        fingerprint,
        key_digest,
        json.as_bytes(),
    )?;
    Ok(key_hash)
}

/// Zero-copy load an [`FftWisdom`] table from `cache` under [`CACHE_NS_FFT_WISDOM`] scoped to
/// `(fingerprint, profile)`.
///
/// On-disk byte corruption or truncation is automatically quarantined/removed by [`MmapDiskCache`]
/// and recovered cleanly as `Ok(None)`. If a cached payload passes checksum verification but
/// contains malformed UTF-8 or invalid `FftWisdom` JSON, it is evicted from `cache` and recovered
/// cleanly as `Ok(None)`.
///
/// # Errors
///
/// Returns [`WisdomCacheError::Fft`] if `profile` is empty, or [`WisdomCacheError::Cache`] for
/// unexpected non-`NotFound` filesystem errors.
pub fn load_wisdom_from_mmap_cache(
    cache: &MmapDiskCache,
    profile: &str,
    fingerprint: &HostFingerprint,
) -> Result<Option<FftWisdom>, WisdomCacheError> {
    let key_digest = derive_wisdom_key_digest(profile, fingerprint)?;

    let Some(entry) = cache.get(CACHE_NS_FFT_WISDOM, fingerprint, key_digest)? else {
        return Ok(None);
    };

    let parsed = std::str::from_utf8(entry.as_slice())
        .ok()
        .and_then(|raw| FftWisdom::import_json(raw).ok());

    if let Some(wisdom) = parsed {
        return Ok(Some(wisdom));
    }

    drop(entry);
    let _ = cache.remove(CACHE_NS_FFT_WISDOM, fingerprint, key_digest);
    Ok(None)
}

/// Persistent zero-copy `mmap`-backed disk cache for [`FftWisdom`] tables built over
/// `cauldrun_scheduler::cache::MmapDiskCache` (`CACHE_NS_FFT_WISDOM`), automatically keyed by the
/// live host's [`HostFingerprint`].
#[derive(Debug)]
pub struct FftWisdomDiskCache {
    cache: MmapDiskCache,
    fingerprint: HostFingerprint,
}

impl FftWisdomDiskCache {
    /// Open or create an [`FftWisdomDiskCache`] using `config` and explicit primary GPU metadata
    /// passed to [`detect_host_fingerprint`].
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError::Cache`] if opening or initializing `MmapDiskCache` fails.
    pub fn open(
        config: MmapCacheConfig,
        gpu_name: &str,
        gpu_is_uma: bool,
    ) -> Result<Self, WisdomCacheError> {
        let fingerprint = detect_host_fingerprint(gpu_name, gpu_is_uma);
        Self::open_with_fingerprint(config, fingerprint)
    }

    /// Open or create an [`FftWisdomDiskCache`] rooted at `root_dir` using default cache quotas
    /// and the current host's detected CPU/ISA fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError::Cache`] if opening or initializing `MmapDiskCache` fails.
    pub fn open_default(root_dir: impl Into<PathBuf>) -> Result<Self, WisdomCacheError> {
        Self::open(
            MmapCacheConfig::new(root_dir),
            "none",
            cfg!(target_vendor = "apple"),
        )
    }

    /// Open or create an [`FftWisdomDiskCache`] bound to an explicit [`HostFingerprint`].
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError::Cache`] if opening or initializing `MmapDiskCache` fails.
    pub fn open_with_fingerprint(
        config: MmapCacheConfig,
        fingerprint: HostFingerprint,
    ) -> Result<Self, WisdomCacheError> {
        let cache = MmapDiskCache::open(config)?;

        Ok(Self { cache, fingerprint })
    }

    /// Atomically persist `wisdom` under `profile` for this host fingerprint.
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError`] if `profile` is empty or the atomic cache write fails.
    pub fn save(&self, profile: &str, wisdom: &FftWisdom) -> Result<[u8; 32], WisdomCacheError> {
        save_wisdom_to_mmap_cache(&self.cache, wisdom, profile, &self.fingerprint)
    }

    /// Zero-copy load `wisdom` stored under `profile`, self-healing corrupt entries as `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError`] if `profile` is empty or an unexpected I/O error occurs.
    pub fn load(&self, profile: &str) -> Result<Option<FftWisdom>, WisdomCacheError> {
        load_wisdom_from_mmap_cache(&self.cache, profile, &self.fingerprint)
    }

    /// Remove the cached [`FftWisdom`] entry stored under `profile`, returning `true` if removed.
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError`] if `profile` is empty or removal fails.
    pub fn remove(&self, profile: &str) -> Result<bool, WisdomCacheError> {
        let key_digest = derive_wisdom_key_digest(profile, &self.fingerprint)?;
        Ok(self
            .cache
            .remove(CACHE_NS_FFT_WISDOM, &self.fingerprint, key_digest)?)
    }

    /// Resolve the deterministic on-disk `.cdc` path for `profile` under [`CACHE_NS_FFT_WISDOM`].
    ///
    /// # Errors
    ///
    /// Returns [`WisdomCacheError::Fft`] if `profile` is empty.
    pub fn entry_path(&self, profile: &str) -> Result<PathBuf, WisdomCacheError> {
        let key_digest = derive_wisdom_key_digest(profile, &self.fingerprint)?;
        Ok(self
            .cache
            .entry_path(CACHE_NS_FFT_WISDOM, &self.fingerprint, key_digest))
    }

    /// Host hardware fingerprint isolating cached wisdom across architectures, caches, and GPUs.
    #[must_use]
    #[inline]
    pub const fn fingerprint(&self) -> &HostFingerprint {
        &self.fingerprint
    }

    /// Point-in-time [`MmapCacheStats`] snapshot from the underlying [`MmapDiskCache`].
    #[must_use]
    #[inline]
    pub fn stats(&self) -> MmapCacheStats {
        self.cache.stats()
    }

    /// Borrow the underlying [`MmapDiskCache`].
    #[must_use]
    #[inline]
    pub const fn cache(&self) -> &MmapDiskCache {
        &self.cache
    }
}
