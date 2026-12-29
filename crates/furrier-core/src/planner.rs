//! Thread-safe, byte-budgeted LRU plan cache (`Planner`), frequency grids, fast-length helpers,
//! and one-shot convenience transform functions.

use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::collections::HashMap;
#[cfg(feature = "std")]
use std::hash::Hash;
#[cfg(feature = "std")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "std")]
use std::sync::{Arc, RwLock};

use broomstick_complex::Complex;
use broomstick_core::Float;

use crate::{CztPlan, DctNorm, DctPlan, DctType, DstPlan, DstType, FftError, FftPlan, RfftPlan};
#[cfg(feature = "std")]
use crate::{
    DctPlan2D, DctPlanNd, DstPlan2D, DstPlanNd, FftPlan2D, FftPlan3D, FftWisdom, PlanEffort,
    RfftPlan2D, RfftPlan3D,
};

#[cfg(feature = "std")]
const DEFAULT_MAX_CACHED_PLANS: usize = 256;
#[cfg(feature = "std")]
const DEFAULT_MAX_CACHED_BYTES: usize = 64 * 1024 * 1024;

#[cfg(feature = "std")]
#[derive(Debug)]
struct CacheInner<K, V> {
    map: HashMap<K, (Arc<V>, usize, AtomicU64)>,
    total_bytes: usize,
}

/// Bounded, byte-budgeted, poison-resilient, thread-safe LRU cache for `Arc<V>` plans.
#[cfg(feature = "std")]
#[derive(Debug)]
struct LruPlanCache<K, V> {
    max_entries: usize,
    max_bytes: usize,
    tick: AtomicU64,
    inner: RwLock<CacheInner<K, V>>,
}

#[cfg(feature = "std")]
impl<K: Eq + Hash + Clone, V> LruPlanCache<K, V> {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            tick: AtomicU64::new(1),
            inner: RwLock::new(CacheInner {
                map: HashMap::new(),
                total_bytes: 0,
            }),
        }
    }

    fn get(&self, key: &K) -> Option<Arc<V>> {
        let guard = self.inner.read().unwrap_or_else(|e| e.into_inner());
        let (val, _, stamp) = guard.map.get(key)?;

        let now = self.tick.fetch_add(1, Ordering::Relaxed);
        stamp.store(now, Ordering::Relaxed);

        Some(Arc::clone(val))
    }

    fn get_or_try_insert(
        &self,
        key: K,
        build: impl FnOnce() -> Result<V, FftError>,
        size_of_plan: impl FnOnce(&V) -> usize,
    ) -> Result<Arc<V>, FftError> {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }

        let val = build()?;
        let bytes = size_of_plan(&val);
        let built = Arc::new(val);

        // Do not wipe out hot cached plans when a single oversized plan exceeds the byte budget.
        if bytes > self.max_bytes {
            return Ok(built);
        }

        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let now = self.tick.fetch_add(1, Ordering::Relaxed);

        if let Some((existing, _, stamp)) = guard.map.get(&key) {
            stamp.store(now, Ordering::Relaxed);
            return Ok(Arc::clone(existing));
        }

        while (guard.map.len() >= self.max_entries
            || guard.total_bytes.saturating_add(bytes) > self.max_bytes)
            && !guard.map.is_empty()
        {
            if let Some(victim_key) = guard
                .map
                .iter()
                .min_by_key(|(_, (_, _, s))| s.load(Ordering::Relaxed))
                .map(|(k, _)| k.clone())
                && let Some((_, v_bytes, _)) = guard.map.remove(&victim_key)
            {
                guard.total_bytes = guard.total_bytes.saturating_sub(v_bytes);
            } else {
                break;
            }
        }

        guard
            .map
            .insert(key, (Arc::clone(&built), bytes, AtomicU64::new(now)));
        guard.total_bytes = guard.total_bytes.saturating_add(bytes);

        Ok(built)
    }

    fn len(&self) -> usize {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .map
            .len()
    }

    fn total_bytes(&self) -> usize {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    fn clear(&self) {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.map.clear();
        guard.total_bytes = 0;
    }
}

/// Return the smallest 7-smooth length (`2^a * 3^b * 5^c * 7^d`) greater than or equal to `target`.
///
/// Mirrors `scipy.fft.next_fast_len`: lengths returned by this function execute via
/// `furrier`'s direct Stockham / 4-step mixed-radix `(2, 3, 4, 5, 7, 8)` SIMD/portable kernels
/// without falling back to Bluestein or composite prime splitting.
/// Returns `1` for `target <= 1`, and saturates at `usize::MAX` if no 7-smooth integer fits.
#[must_use]
pub fn next_fast_len(target: usize) -> usize {
    if target <= 10 {
        return target.max(1);
    }

    let mut best = usize::MAX;
    let mut p7 = 1usize;

    loop {
        let mut p57 = p7;
        loop {
            let mut p357 = p57;
            loop {
                let mut n = p357;
                while n < target {
                    match n.checked_mul(2) {
                        Some(next) => n = next,
                        None => {
                            n = usize::MAX;
                            break;
                        }
                    }
                }

                if n < best {
                    best = n;
                    if best == target {
                        return target;
                    }
                }

                if p357 >= target {
                    break;
                }

                match p357.checked_mul(3) {
                    Some(next) => p357 = next,
                    None => break,
                }
            }

            if p57 >= target {
                break;
            }

            match p57.checked_mul(5) {
                Some(next) => p57 = next,
                None => break,
            }
        }

        if p7 >= target {
            break;
        }

        match p7.checked_mul(7) {
            Some(next) => p7 = next,
            None => break,
        }
    }

    best
}

/// Return the discrete Fourier transform sample frequencies for an `n`-point complex FFT
/// given sample spacing `d = 1 / fs`.
///
/// Matches NumPy `numpy.fft.fftfreq(n, d=sample_spacing)`:
/// - Even `n`: `[0, 1, ..., n/2 - 1, -n/2, ..., -1] / (sample_spacing * n)`
/// - Odd `n`:  `[0, 1, ..., (n-1)/2, -(n-1)/2, ..., -1] / (sample_spacing * n)`
///
/// Returns `Ok(Vec::new())` when `n == 0`.
///
/// # Errors
///
/// Returns [`FftError::InvalidParameter`] if `sample_spacing` is non-positive or non-finite.
pub fn fftfreq<F: Float>(n: usize, sample_spacing: F) -> Result<Vec<F>, FftError> {
    let d = sample_spacing.to_f64();
    if !d.is_finite() || d <= 0.0 {
        return Err(FftError::InvalidParameter {
            message: "sample_spacing must be positive and finite".into(),
        });
    }

    if n == 0 {
        return Ok(Vec::new());
    }

    let inv_dn = 1.0 / (d * (n as f64));
    let pos = n.div_ceil(2);

    Ok((0..n)
        .map(|k| {
            let signed = if k < pos {
                k as f64
            } else {
                (k as f64) - (n as f64)
            };
            F::from_f64(signed * inv_dn)
        })
        .collect())
}

/// Return the discrete Fourier transform frequencies (in Hz) for an `n`-point complex FFT
/// sampled at `sample_rate_hz = 1 / sample_spacing`.
///
/// # Errors
///
/// Returns [`FftError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite.
pub fn fftfreq_hz<F: Float>(n: usize, sample_rate_hz: F) -> Result<Vec<F>, FftError> {
    let fs = sample_rate_hz.to_f64();
    if !fs.is_finite() || fs <= 0.0 {
        return Err(FftError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    if n == 0 {
        return Ok(Vec::new());
    }

    let df = fs / (n as f64);
    let pos = n.div_ceil(2);

    Ok((0..n)
        .map(|k| {
            let signed = if k < pos {
                k as f64
            } else {
                (k as f64) - (n as f64)
            };
            F::from_f64(signed * df)
        })
        .collect())
}

/// Return the non-negative discrete Fourier transform frequencies for an `n`-point real FFT
/// given sample spacing `d = 1 / fs`.
///
/// Matches NumPy `numpy.fft.rfftfreq(n, d=sample_spacing)`:
/// `[0, 1, ..., n/2] / (sample_spacing * n)` (length `n / 2 + 1`, or empty when `n == 0`).
///
/// # Errors
///
/// Returns [`FftError::InvalidParameter`] if `sample_spacing` is non-positive or non-finite.
pub fn rfftfreq<F: Float>(n: usize, sample_spacing: F) -> Result<Vec<F>, FftError> {
    let d = sample_spacing.to_f64();
    if !d.is_finite() || d <= 0.0 {
        return Err(FftError::InvalidParameter {
            message: "sample_spacing must be positive and finite".into(),
        });
    }

    if n == 0 {
        return Ok(Vec::new());
    }

    let inv_dn = 1.0 / (d * (n as f64));
    Ok((0..=n / 2)
        .map(|k| F::from_f64((k as f64) * inv_dn))
        .collect())
}

/// Return the non-negative real-FFT bin frequencies (in Hz) sampled at `sample_rate_hz`.
///
/// # Errors
///
/// Returns [`FftError::InvalidParameter`] if `sample_rate_hz` is non-positive or non-finite.
pub fn rfftfreq_hz<F: Float>(n: usize, sample_rate_hz: F) -> Result<Vec<F>, FftError> {
    let fs = sample_rate_hz.to_f64();
    if !fs.is_finite() || fs <= 0.0 {
        return Err(FftError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    if n == 0 {
        return Ok(Vec::new());
    }

    let df = fs / (n as f64);
    Ok((0..=n / 2).map(|k| F::from_f64((k as f64) * df)).collect())
}

#[cfg(feature = "std")]
type DctNdCacheKey = (Vec<usize>, Vec<usize>, DctType, DctNorm);

#[cfg(feature = "std")]
type DstNdCacheKey = (Vec<usize>, Vec<usize>, DstType, DctNorm);

/// Unified, thread-safe, byte-budgeted LRU cache for 1D/2D/3D/ND complex FFT, real FFT,
/// DCT, and DST plans.
///
/// Automatically shares cached 1D `Arc` subplans across 2D, 3D, and RFFT plans to avoid
/// redundant twiddle computation and memory duplication, and enforces both entry-count and
/// memory-byte ceilings per transform family.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct Planner<F: Float> {
    fft_1d: LruPlanCache<usize, FftPlan<F>>,
    fft_2d: LruPlanCache<(usize, usize), FftPlan2D<F>>,
    fft_3d: LruPlanCache<(usize, usize, usize), FftPlan3D<F>>,
    fft_nd: LruPlanCache<(Vec<usize>, Vec<usize>), crate::FftPlanNd<F>>,
    rfft_1d: LruPlanCache<usize, RfftPlan<F>>,
    rfft_2d: LruPlanCache<(usize, usize), RfftPlan2D<F>>,
    rfft_3d: LruPlanCache<(usize, usize, usize), RfftPlan3D<F>>,
    rfft_nd: LruPlanCache<Vec<usize>, crate::RfftPlanNd<F>>,
    dct_1d: LruPlanCache<(usize, DctType, DctNorm), DctPlan<F>>,
    dst_1d: LruPlanCache<(usize, DstType, DctNorm), DstPlan<F>>,
    dct_2d: LruPlanCache<(usize, usize, DctType, DctNorm), DctPlan2D<F>>,
    dst_2d: LruPlanCache<(usize, usize, DstType, DctNorm), DstPlan2D<F>>,
    dct_nd: LruPlanCache<DctNdCacheKey, DctPlanNd<F>>,
    dst_nd: LruPlanCache<DstNdCacheKey, DstPlanNd<F>>,
    wisdom: RwLock<FftWisdom>,
    default_effort: PlanEffort,
}

#[cfg(feature = "std")]
impl<F: Float> Default for Planner<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Composable builder for [`Planner`] allowing simultaneous configuration of entry/byte limits,
/// pre-seeded [`FftWisdom`], and default [`PlanEffort`].
#[cfg(feature = "std")]
#[derive(Clone, Debug)]
pub struct PlannerBuilder {
    max_entries: usize,
    max_bytes: usize,
    wisdom: FftWisdom,
    default_effort: PlanEffort,
}

#[cfg(feature = "std")]
impl Default for PlannerBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "std")]
impl PlannerBuilder {
    /// Start a builder with default cache limits (256 plans and 64 MiB per family), empty wisdom,
    /// and [`PlanEffort::Estimate`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_entries: DEFAULT_MAX_CACHED_PLANS,
            max_bytes: DEFAULT_MAX_CACHED_BYTES,
            wisdom: FftWisdom::new(),
            default_effort: PlanEffort::Estimate,
        }
    }

    /// Set the maximum number of cached plans per transform family.
    #[must_use]
    #[inline]
    pub const fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries;
        self
    }

    /// Set the maximum byte budget per transform family.
    #[must_use]
    #[inline]
    pub const fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Set both entry count and byte budget ceilings per transform family.
    #[must_use]
    #[inline]
    pub const fn with_limits(mut self, max_entries: usize, max_bytes: usize) -> Self {
        self.max_entries = max_entries;
        self.max_bytes = max_bytes;
        self
    }

    /// Pre-seed the planner with a host-calibrated [`FftWisdom`] table.
    #[must_use]
    pub fn with_wisdom(mut self, wisdom: FftWisdom) -> Self {
        self.wisdom = wisdom;
        self
    }

    /// Set the default [`PlanEffort`] used when building uncached 1D plans.
    #[must_use]
    #[inline]
    pub const fn with_effort(mut self, effort: PlanEffort) -> Self {
        self.default_effort = effort;
        self
    }

    /// Construct the configured [`Planner<F>`].
    #[must_use]
    pub fn build<F: Float>(self) -> Planner<F> {
        let mut planner = Planner::with_limits(self.max_entries, self.max_bytes);
        *planner.wisdom.write().unwrap_or_else(|e| e.into_inner()) = self.wisdom;
        planner.default_effort = self.default_effort;
        planner
    }
}

#[cfg(feature = "std")]
impl<F: Float> Planner<F> {
    /// Return a composable [`PlannerBuilder`] to combine cache limits, wisdom, and effort.
    #[must_use]
    pub fn builder() -> PlannerBuilder {
        PlannerBuilder::new()
    }

    /// Create a unified planner with default cache limits (256 plans and 64 MiB per family).
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(DEFAULT_MAX_CACHED_PLANS, DEFAULT_MAX_CACHED_BYTES)
    }

    /// Create a unified planner caching up to `max_entries` plans per family (with the default
    /// 64 MiB byte ceiling per family).
    #[must_use]
    pub fn with_max_entries(max_entries: usize) -> Self {
        Self::with_limits(max_entries, DEFAULT_MAX_CACHED_BYTES)
    }

    /// Create a unified planner enforcing both `max_entries` and `max_bytes` per family.
    #[must_use]
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            fft_1d: LruPlanCache::new(max_entries, max_bytes),
            fft_2d: LruPlanCache::new(max_entries, max_bytes),
            fft_3d: LruPlanCache::new(max_entries, max_bytes),
            fft_nd: LruPlanCache::new(max_entries, max_bytes),
            rfft_1d: LruPlanCache::new(max_entries, max_bytes),
            rfft_2d: LruPlanCache::new(max_entries, max_bytes),
            rfft_3d: LruPlanCache::new(max_entries, max_bytes),
            rfft_nd: LruPlanCache::new(max_entries, max_bytes),
            dct_1d: LruPlanCache::new(max_entries, max_bytes),
            dst_1d: LruPlanCache::new(max_entries, max_bytes),
            dct_2d: LruPlanCache::new(max_entries, max_bytes),
            dst_2d: LruPlanCache::new(max_entries, max_bytes),
            dct_nd: LruPlanCache::new(max_entries, max_bytes),
            dst_nd: LruPlanCache::new(max_entries, max_bytes),
            wisdom: RwLock::new(FftWisdom::new()),
            default_effort: PlanEffort::Estimate,
        }
    }

    /// Create a unified planner pre-seeded with a host-calibrated [`FftWisdom`] table.
    #[must_use]
    pub fn with_wisdom(wisdom: FftWisdom) -> Self {
        let planner = Self::new();
        *planner.wisdom.write().unwrap_or_else(|e| e.into_inner()) = wisdom;
        planner
    }

    /// Create a unified planner using `effort` whenever uncached 1D plans are built.
    #[must_use]
    pub fn with_effort(effort: PlanEffort) -> Self {
        let mut planner = Self::new();
        planner.default_effort = effort;
        planner
    }

    /// Merge entries from `wisdom` into this planner's internal wisdom table.
    pub fn import_wisdom(&self, wisdom: &FftWisdom) {
        self.wisdom
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .merge(wisdom);
    }

    /// Clone a snapshot of this planner's accumulated [`FftWisdom`] table for serialization.
    #[must_use]
    pub fn export_wisdom(&self) -> FftWisdom {
        self.wisdom
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Retrieve or build a cached 1D complex FFT plan using the planner's wisdom and default effort.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal transform sizes overflow `usize`.
    pub fn plan_fft_1d(&self, len: usize) -> Result<Arc<FftPlan<F>>, FftError> {
        self.plan_fft_1d_with_effort(len, self.default_effort)
    }

    /// Retrieve or build a cached 1D complex FFT plan at an explicit [`PlanEffort`],
    /// consulting and updating this planner's [`FftWisdom`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal transform sizes overflow `usize`.
    pub fn plan_fft_1d_with_effort(
        &self,
        len: usize,
        effort: PlanEffort,
    ) -> Result<Arc<FftPlan<F>>, FftError> {
        self.fft_1d.get_or_try_insert(
            len,
            || {
                if effort == PlanEffort::Estimate {
                    let guard = self.wisdom.read().unwrap_or_else(|e| e.into_inner());
                    FftPlan::with_wisdom(len, &guard)
                } else {
                    let mut guard = self.wisdom.write().unwrap_or_else(|e| e.into_inner());
                    FftPlan::new_with_effort(len, effort, &mut guard)
                }
            },
            FftPlan::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 2D complex FFT plan (sharing cached 1D row/column plans).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn plan_fft_2d(&self, rows: usize, cols: usize) -> Result<Arc<FftPlan2D<F>>, FftError> {
        self.fft_2d.get_or_try_insert(
            (rows, cols),
            || {
                let row_plan = self.plan_fft_1d(cols)?;
                let col_plan = self.plan_fft_1d(rows)?;
                FftPlan2D::from_plans(row_plan, col_plan)
            },
            FftPlan2D::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 3D complex FFT plan (sharing cached 1D and 2D subplans).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or
    /// [`FftError::SizeOverflow`] if `d0 * d1 * d2` or internal scratch dimensions overflow `usize`.
    pub fn plan_fft_3d(
        &self,
        d0: usize,
        d1: usize,
        d2: usize,
    ) -> Result<Arc<FftPlan3D<F>>, FftError> {
        self.fft_3d.get_or_try_insert(
            (d0, d1, d2),
            || {
                let axis0 = self.plan_fft_1d(d0)?;
                let plane = self.plan_fft_2d(d1, d2)?;
                FftPlan3D::from_plans(axis0, plane)
            },
            FftPlan3D::estimated_bytes,
        )
    }

    /// Retrieve or build a cached arbitrary-rank N-dimensional complex FFT plan over all axes.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count or internal sizes overflow `usize`.
    pub fn plan_fft_nd(&self, shape: &[usize]) -> Result<Arc<crate::FftPlanNd<F>>, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        self.plan_fft_nd_axes(shape, &axes)
    }

    /// Retrieve or build a cached axis-selective N-dimensional complex FFT plan.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::SizeOverflow`] if the element count or internal sizes overflow `usize`.
    /// - [`FftError::InvalidParameter`] if any axis is `>= shape.len()` or duplicated.
    pub fn plan_fft_nd_axes(
        &self,
        shape: &[usize],
        axes: &[usize],
    ) -> Result<Arc<crate::FftPlanNd<F>>, FftError> {
        self.fft_nd.get_or_try_insert(
            (shape.to_vec(), axes.to_vec()),
            || crate::FftPlanNd::new_axes(shape, axes),
            crate::FftPlanNd::estimated_bytes,
        )
    }

    /// Retrieve or build a cached arbitrary-rank N-dimensional real-to-complex FFT plan.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count or internal sizes overflow `usize`.
    pub fn plan_rfft_nd(&self, shape: &[usize]) -> Result<Arc<crate::RfftPlanNd<F>>, FftError> {
        self.rfft_nd.get_or_try_insert(
            shape.to_vec(),
            || crate::RfftPlanNd::new(shape),
            crate::RfftPlanNd::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 1D real FFT plan (sharing its inner 1D complex plan).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal transform sizes overflow `usize`.
    pub fn plan_rfft_1d(&self, len: usize) -> Result<Arc<RfftPlan<F>>, FftError> {
        self.rfft_1d.get_or_try_insert(
            len,
            || {
                if len == 0 {
                    return Err(FftError::ZeroLength);
                }

                if len == 1 {
                    return RfftPlan::new(1);
                }

                if len.is_multiple_of(2) {
                    let half_plan = self.plan_fft_1d(len / 2)?;
                    Ok(RfftPlan::from_even_plan(len, half_plan))
                } else {
                    let guard = self.wisdom.read().unwrap_or_else(|e| e.into_inner());
                    RfftPlan::with_wisdom(len, &guard)
                }
            },
            RfftPlan::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 2D real FFT plan (sharing cached 1D plans).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn plan_rfft_2d(&self, rows: usize, cols: usize) -> Result<Arc<RfftPlan2D<F>>, FftError> {
        self.rfft_2d.get_or_try_insert(
            (rows, cols),
            || {
                let row_plan = self.plan_rfft_1d(cols)?;
                let col_plan = self.plan_fft_1d(rows)?;
                RfftPlan2D::from_plans(row_plan, col_plan)
            },
            RfftPlan2D::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 3D real FFT plan (sharing cached 1D and 2D plans).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or
    /// [`FftError::SizeOverflow`] if `d0 * d1 * d2` or internal scratch dimensions overflow `usize`.
    pub fn plan_rfft_3d(
        &self,
        d0: usize,
        d1: usize,
        d2: usize,
    ) -> Result<Arc<RfftPlan3D<F>>, FftError> {
        self.rfft_3d.get_or_try_insert(
            (d0, d1, d2),
            || {
                let axis0 = self.plan_fft_1d(d0)?;
                let plane = self.plan_rfft_2d(d1, d2)?;
                RfftPlan3D::from_plans(axis0, plane)
            },
            RfftPlan3D::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 1D DCT plan.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`, [`FftError::LengthTooSmall`] if
    /// `dct_type == DctType::Type1` and `len < 2`, or [`FftError::SizeOverflow`] if internal
    /// transform sizes overflow `usize`.
    pub fn plan_dct_1d(
        &self,
        len: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Arc<DctPlan<F>>, FftError> {
        self.dct_1d.get_or_try_insert(
            (len, dct_type, norm),
            || DctPlan::new(len, dct_type, norm),
            DctPlan::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 1D DST plan.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal transform sizes overflow `usize`.
    pub fn plan_dst_1d(
        &self,
        len: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Arc<DstPlan<F>>, FftError> {
        self.dst_1d.get_or_try_insert(
            (len, dst_type, norm),
            || DstPlan::new(len, dst_type, norm),
            DstPlan::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 2D DCT plan (sharing cached 1D DCT subplans).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`,
    /// [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and either dimension is `< 2`,
    /// or [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn plan_dct_2d(
        &self,
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Arc<DctPlan2D<F>>, FftError> {
        self.dct_2d.get_or_try_insert(
            (rows, cols, dct_type, norm),
            || {
                let row_plan = self.plan_dct_1d(cols, dct_type, norm)?;
                let col_plan = self.plan_dct_1d(rows, dct_type, norm)?;
                DctPlan2D::from_plans(row_plan, col_plan)
            },
            DctPlan2D::estimated_bytes,
        )
    }

    /// Retrieve or build a cached 2D DST plan (sharing cached 1D DST subplans).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn plan_dst_2d(
        &self,
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Arc<DstPlan2D<F>>, FftError> {
        self.dst_2d.get_or_try_insert(
            (rows, cols, dst_type, norm),
            || {
                let row_plan = self.plan_dst_1d(cols, dst_type, norm)?;
                let col_plan = self.plan_dst_1d(rows, dst_type, norm)?;
                DstPlan2D::from_plans(row_plan, col_plan)
            },
            DstPlan2D::estimated_bytes,
        )
    }

    /// Retrieve or build a cached arbitrary-rank N-dimensional DCT plan over all axes.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and any axis has length `< 2`.
    /// - [`FftError::SizeOverflow`] if the element count or internal scratch dimensions overflow `usize`.
    pub fn plan_dct_nd(
        &self,
        shape: &[usize],
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Arc<DctPlanNd<F>>, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        self.plan_dct_nd_axes(shape, &axes, dct_type, norm)
    }

    /// Retrieve or build a cached axis-selective N-dimensional DCT plan.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and any transformed axis has length `< 2`.
    /// - [`FftError::InvalidParameter`] if any axis is `>= shape.len()` or duplicated.
    /// - [`FftError::SizeOverflow`] if the element count or internal scratch dimensions overflow `usize`.
    pub fn plan_dct_nd_axes(
        &self,
        shape: &[usize],
        axes: &[usize],
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Arc<DctPlanNd<F>>, FftError> {
        self.dct_nd.get_or_try_insert(
            (shape.to_vec(), axes.to_vec(), dct_type, norm),
            || DctPlanNd::new_axes(shape, axes, dct_type, norm),
            DctPlanNd::estimated_bytes,
        )
    }

    /// Retrieve or build a cached arbitrary-rank N-dimensional DST plan over all axes.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count or internal scratch dimensions overflow `usize`.
    pub fn plan_dst_nd(
        &self,
        shape: &[usize],
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Arc<DstPlanNd<F>>, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        self.plan_dst_nd_axes(shape, &axes, dst_type, norm)
    }

    /// Retrieve or build a cached axis-selective N-dimensional DST plan.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::InvalidParameter`] if any axis is `>= shape.len()` or duplicated.
    /// - [`FftError::SizeOverflow`] if the element count or internal scratch dimensions overflow `usize`.
    pub fn plan_dst_nd_axes(
        &self,
        shape: &[usize],
        axes: &[usize],
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Arc<DstPlanNd<F>>, FftError> {
        self.dst_nd.get_or_try_insert(
            (shape.to_vec(), axes.to_vec(), dst_type, norm),
            || DstPlanNd::new_axes(shape, axes, dst_type, norm),
            DstPlanNd::estimated_bytes,
        )
    }

    /// Number of currently cached 1D complex FFT plans.
    #[must_use]
    pub fn cached_fft_1d(&self) -> usize {
        self.fft_1d.len()
    }

    /// Number of currently cached 1D real FFT plans.
    #[must_use]
    pub fn cached_rfft_1d(&self) -> usize {
        self.rfft_1d.len()
    }

    /// Total estimated heap bytes currently tracked across all cached plan tables.
    #[must_use]
    pub fn estimated_cached_bytes(&self) -> usize {
        self.fft_1d.total_bytes()
            + self.fft_2d.total_bytes()
            + self.fft_3d.total_bytes()
            + self.fft_nd.total_bytes()
            + self.rfft_1d.total_bytes()
            + self.rfft_2d.total_bytes()
            + self.rfft_3d.total_bytes()
            + self.rfft_nd.total_bytes()
            + self.dct_1d.total_bytes()
            + self.dst_1d.total_bytes()
            + self.dct_2d.total_bytes()
            + self.dst_2d.total_bytes()
            + self.dct_nd.total_bytes()
            + self.dst_nd.total_bytes()
    }

    /// Evict all cached plans across every transform family.
    pub fn clear(&self) {
        self.fft_1d.clear();
        self.fft_2d.clear();
        self.fft_3d.clear();
        self.fft_nd.clear();
        self.rfft_1d.clear();
        self.rfft_2d.clear();
        self.rfft_3d.clear();
        self.rfft_nd.clear();
        self.dct_1d.clear();
        self.dst_1d.clear();
        self.dct_2d.clear();
        self.dst_2d.clear();
        self.dct_nd.clear();
        self.dst_nd.clear();
    }
}

// ============================================================================
// One-Shot Convenience Transform Helpers
// ============================================================================

/// One-shot forward 1D complex FFT (allocates a plan and output vector).
///
/// Prefer [`FftPlan`] or [`Planner`] when running repeated transforms of the same length.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `input` is empty, or [`FftError::SizeOverflow`] if
/// internal transform sizes overflow `usize`.
pub fn fft<F: Float>(input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
    FftPlan::new(input.len())?.forward(input)
}

/// One-shot unnormalized inverse 1D complex FFT.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `input` is empty, or [`FftError::SizeOverflow`] if
/// internal transform sizes overflow `usize`.
pub fn ifft<F: Float>(input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
    FftPlan::new(input.len())?.inverse(input)
}

/// One-shot `1 / N`-normalized inverse 1D complex FFT.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `input` is empty, or [`FftError::SizeOverflow`] if
/// internal transform sizes overflow `usize`.
pub fn ifft_normalized<F: Float>(input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
    FftPlan::new(input.len())?.inverse_normalized(input)
}

/// One-shot forward 1D real-to-complex FFT returning `input.len() / 2 + 1` Hermitian bins.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `input` is empty, or [`FftError::SizeOverflow`] if
/// internal transform sizes overflow `usize`.
pub fn rfft<F: Float>(input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
    RfftPlan::new(input.len())?.forward(input)
}

/// One-shot unnormalized inverse 1D complex-to-real FFT producing `output_len` real samples.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `output_len == 0`, [`FftError::LengthMismatch`] if
/// `spectrum.len() != output_len / 2 + 1`, or [`FftError::SizeOverflow`] if internal transform
/// sizes overflow `usize`.
pub fn irfft<F: Float>(spectrum: &[Complex<F>], output_len: usize) -> Result<Vec<F>, FftError> {
    RfftPlan::new(output_len)?.inverse(spectrum)
}

/// One-shot `1 / N`-normalized inverse 1D complex-to-real FFT producing `output_len` real samples.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `output_len == 0`, [`FftError::LengthMismatch`] if
/// `spectrum.len() != output_len / 2 + 1`, or [`FftError::SizeOverflow`] if internal transform
/// sizes overflow `usize`.
pub fn irfft_normalized<F: Float>(
    spectrum: &[Complex<F>],
    output_len: usize,
) -> Result<Vec<F>, FftError> {
    RfftPlan::new(output_len)?.inverse_normalized(spectrum)
}

/// One-shot 1D Discrete Cosine Transform (Types I–IV).
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `input` is empty, [`FftError::LengthTooSmall`] if
/// `dct_type == DctType::Type1` and `input.len() < 2`, or [`FftError::SizeOverflow`] if
/// internal transform sizes overflow `usize`.
pub fn dct<F: Float>(input: &[F], dct_type: DctType, norm: DctNorm) -> Result<Vec<F>, FftError> {
    DctPlan::new(input.len(), dct_type, norm)?.process(input)
}

/// One-shot 1D Discrete Sine Transform (Types I–IV).
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `input` is empty, or [`FftError::SizeOverflow`] if
/// internal transform sizes overflow `usize`.
pub fn dst<F: Float>(input: &[F], dst_type: DstType, norm: DctNorm) -> Result<Vec<F>, FftError> {
    DstPlan::new(input.len(), dst_type, norm)?.process(input)
}

/// One-shot Chirp-Z Transform evaluating `output_len` spiral points `z_k = a * w^{-k}`.
///
/// # Errors
///
/// - [`FftError::ZeroLength`] if `input` is empty or `output_len == 0`.
/// - [`FftError::InvalidParameter`] if `w` or `a` is zero, non-finite, or causes exponential
///   spiral overflow.
/// - [`FftError::SizeOverflow`] if `input.len() + output_len - 1` or internal FFT sizes overflow `usize`.
pub fn czt<F: Float>(
    input: &[Complex<F>],
    output_len: usize,
    w: Complex<F>,
    a: Complex<F>,
) -> Result<Vec<Complex<F>>, FftError> {
    CztPlan::new(input.len(), output_len, w, a)?.process(input)
}

/// One-shot unit-circle Zoom-FFT on a complex signal across `[f_start_hz, f_end_hz]`.
///
/// # Errors
///
/// - [`FftError::ZeroLength`] if `input` is empty or `output_len == 0`.
/// - [`FftError::InvalidParameter`] if `sample_rate_hz <= 0` or any frequency parameter is non-finite.
/// - [`FftError::SizeOverflow`] if internal convolution sizes overflow `usize`.
pub fn zoom_fft<F: Float>(
    input: &[Complex<F>],
    output_len: usize,
    f_start_hz: F,
    f_end_hz: F,
    sample_rate_hz: F,
    endpoint: bool,
) -> Result<Vec<Complex<F>>, FftError> {
    CztPlan::zoom_fft_hz(
        input.len(),
        output_len,
        f_start_hz,
        f_end_hz,
        sample_rate_hz,
        endpoint,
    )?
    .process(input)
}

/// One-shot unit-circle Zoom-FFT on a real signal across `[f_start_hz, f_end_hz]`.
///
/// # Errors
///
/// - [`FftError::ZeroLength`] if `input` is empty or `output_len == 0`.
/// - [`FftError::InvalidParameter`] if `sample_rate_hz <= 0` or any frequency parameter is non-finite.
/// - [`FftError::SizeOverflow`] if internal convolution sizes overflow `usize`.
pub fn zoom_fft_real<F: Float>(
    input: &[F],
    output_len: usize,
    f_start_hz: F,
    f_end_hz: F,
    sample_rate_hz: F,
    endpoint: bool,
) -> Result<Vec<Complex<F>>, FftError> {
    CztPlan::zoom_fft_hz(
        input.len(),
        output_len,
        f_start_hz,
        f_end_hz,
        sample_rate_hz,
        endpoint,
    )?
    .process_real(input)
}
