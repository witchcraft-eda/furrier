//! Distributed multi-GPU / multi-node 3D Slab & Pencil FFT and RFFT built over
//! `cauldrun-cluster` (`#![forbid(unsafe_code)]`, `std`).
//!
//! Splits large 3D transforms across a fleet of [`DistributedFftWorker`] nodes (spanning local
//! processes, multiple GPUs, or LAN peers such as Apple Silicon Mac + Zen 5 / RX 9070 XT):
//!
//! - [`DistributedDecomposition::Slab`]: 1D Z-slab decomposition (Phase 1 remote 2D XY-slab
//!   FFTs → all-to-all transpose → Phase 2 remote 1D Z-pencil FFTs).
//! - [`DistributedDecomposition::Pencil`]: 2D `px × py` pencil decomposition (Phase 1 X-pencils →
//!   transpose → Phase 2 Y-pencils → transpose → Phase 3 Z-pencils), breaking single-node VRAM
//!   and RAM ceilings for 3D EM, lithography, and spectral PDE solvers.
//! - [`DistributedRfftPlan3D`]: Distributed Hermitian half-spectrum 3D real-to-complex /
//!   complex-to-real FFT (`nz / 2 + 1` complex Z-bins).
//!
//! Each remote worker automatically executes its local slabs/pencils through [`crate::auto::SpectralEngine`]
//! when `use_auto_engine` is enabled, seamlessly engaging Apple Metal or AMD HIP on GPU-equipped
//! peers while matching single-node `AutoFftPlan3D` / `FftPlan3D` to `< 1e-12` (`f64`).

use std::cell::RefCell;
use std::fmt;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, OnceLock};

use cauldrun_cluster::{
    ArtifactPolicy, BlobStore, ChunkSpec, ClusterCancelToken, ClusterClient, ClusterError,
    ClusterJob, ClusterJobReport, ClusterRoutingOptions, ClusterWorker, NodeTlsIdentity,
    PeerHardwareSummary, PoliteWorkstationConfig, PullCoordinator, PullWorker, RemoteChunkContext,
    WorkerCapabilities, WorkloadAffinity,
};
use cauldrun_scheduler::HardwareWisdom;
use furrier_core::{Complex, Direction, FftError, Float, Normalization};

use crate::auto::{
    AutoFftPlan, AutoFftPlan2D, AutoPolicy, AutoRfftPlan, AutoScalar, AutoWorkspace, SpectralEngine,
};

// ============================================================================
// Wire Protocol Constants (`FF3D` Binary Chunk Header)
// ============================================================================

const MAGIC: [u8; 4] = *b"FF3D";
const HEADER_BYTES: usize = 24;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TaskKind {
    ComplexF64Batch1D = 0,
    ComplexF32Batch1D = 1,
    ComplexF64Batch2D = 2,
    ComplexF32Batch2D = 3,
    RealF64R2CBatch1D = 4,
    RealF32R2CBatch1D = 5,
    RealF64C2RBatch1D = 6,
    RealF32C2RBatch1D = 7,
}

impl TaskKind {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::ComplexF64Batch1D),
            1 => Ok(Self::ComplexF32Batch1D),
            2 => Ok(Self::ComplexF64Batch2D),
            3 => Ok(Self::ComplexF32Batch2D),
            4 => Ok(Self::RealF64R2CBatch1D),
            5 => Ok(Self::RealF32R2CBatch1D),
            6 => Ok(Self::RealF64C2RBatch1D),
            7 => Ok(Self::RealF32C2RBatch1D),
            _ => Err(format!("unknown FF3D task kind {v}")),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WireDir {
    Forward = 0,
    Inverse = 1,
    InverseNormalized = 2,
}

impl WireDir {
    fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Forward),
            1 => Ok(Self::Inverse),
            2 => Ok(Self::InverseNormalized),
            _ => Err(format!("unknown FF3D direction tag {v}")),
        }
    }
}

// ============================================================================
// Errors, Configuration & Telemetry
// ============================================================================

/// Error returned by [`DistributedFftWorker`], [`DistributedFftPlan3D`], and
/// [`DistributedRfftPlan3D`].
#[derive(Debug)]
pub enum DistributedFftError {
    /// Local FFT parameter or validation failure.
    Fft(FftError),

    /// Underlying `cauldrun-cluster` transport, worker, or cancellation error.
    Cluster(ClusterError),

    /// Protocol framing or worker payload decoding mismatch.
    Protocol {
        /// Human-readable description of the mismatch.
        message: String,
    },
}

impl fmt::Display for DistributedFftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fft(e) => write!(f, "{e}"),
            Self::Cluster(e) => write!(f, "{e}"),
            Self::Protocol { message } => write!(f, "distributed FFT protocol error: {message}"),
        }
    }
}

impl std::error::Error for DistributedFftError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fft(e) => Some(e),
            Self::Cluster(e) => Some(e),
            Self::Protocol { .. } => None,
        }
    }
}

impl From<FftError> for DistributedFftError {
    fn from(err: FftError) -> Self {
        Self::Fft(err)
    }
}

impl From<ClusterError> for DistributedFftError {
    fn from(err: ClusterError) -> Self {
        Self::Cluster(err)
    }
}

/// Spatial domain decomposition strategy for distributed 3D FFTs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DistributedDecomposition {
    /// 1D Z-slab decomposition (`num_slabs` remote chunks per phase):
    /// Phase 1 executes remote 2D XY-plane FFTs per slab, transposes across nodes, and Phase 2
    /// executes remote 1D Z-pencil FFTs.
    Slab {
        /// Number of Z-slab chunks (clamped to `1..=nz` / `1..=nx*ny`).
        num_slabs: usize,
    },

    /// 2D `px × py` pencil decomposition (2DECOMP&FFT / HeFFTe style):
    /// Phase 1 X-pencils → transpose → Phase 2 Y-pencils → transpose → Phase 3 Z-pencils.
    Pencil {
        /// Partition count along first transverse axis (`>= 1`).
        px: usize,
        /// Partition count along second transverse axis (`>= 1`).
        py: usize,
    },
}

/// Configuration for [`DistributedFftPlan3D`] and [`DistributedRfftPlan3D`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributedFftConfig {
    /// Domain decomposition strategy (`Slab` or `Pencil`).
    pub decomposition: DistributedDecomposition,

    /// When `true`, workers execute local slabs/pencils through [`SpectralEngine`] so Apple Metal
    /// or AMD HIP GPUs are engaged automatically on GPU-capable nodes (default `true`).
    pub use_auto_engine: bool,

    /// Deterministic job seed passed to `cauldrun-cluster` (`0xF033_1E3D` by default).
    pub job_seed: u64,

    /// Heterogeneous peer routing, cost-tier, straggler recovery, and [`WorkloadAffinity`]
    /// preferences used when submitting 3D Slab/Pencil phases through [`PullCoordinator`].
    pub routing: ClusterRoutingOptions,
}

impl DistributedFftConfig {
    /// Create a 2D `px × py` pencil-decomposed distributed 3D FFT configuration.
    #[must_use]
    pub const fn pencil(px: usize, py: usize) -> Self {
        Self {
            decomposition: DistributedDecomposition::Pencil { px, py },
            use_auto_engine: true,
            job_seed: 0xF033_1E3D,
            routing: ClusterRoutingOptions {
                cost_tier_policy: cauldrun_cluster::CostTierPolicy::PreferLowestCost,
                max_cost_tier: None,
                require_gpu: false,
                min_vram_bytes: 0,
                straggler_policy: cauldrun_cluster::StragglerPolicy {
                    enabled: false,
                    slowdown_factor_x100: 200,
                    min_completed_samples: 2,
                    min_straggler_age: std::time::Duration::from_millis(20),
                    speculate_on_pause: true,
                },
                workload_affinity: WorkloadAffinity::Balanced,
            },
        }
    }

    /// Create a 1D Z-slab-decomposed distributed 3D FFT configuration.
    #[must_use]
    pub const fn slab(num_slabs: usize) -> Self {
        Self {
            decomposition: DistributedDecomposition::Slab { num_slabs },
            use_auto_engine: true,
            job_seed: 0xF033_1E3D,
            routing: ClusterRoutingOptions {
                cost_tier_policy: cauldrun_cluster::CostTierPolicy::PreferLowestCost,
                max_cost_tier: None,
                require_gpu: false,
                min_vram_bytes: 0,
                straggler_policy: cauldrun_cluster::StragglerPolicy {
                    enabled: false,
                    slowdown_factor_x100: 200,
                    min_completed_samples: 2,
                    min_straggler_age: std::time::Duration::from_millis(20),
                    speculate_on_pause: true,
                },
                workload_affinity: WorkloadAffinity::Balanced,
            },
        }
    }

    /// Toggle whether remote workers route local transforms through [`SpectralEngine`] (GPU/CPU)
    /// vs pure CPU `FftPlan`.
    #[must_use]
    #[inline]
    pub const fn with_use_auto_engine(mut self, use_auto_engine: bool) -> Self {
        self.use_auto_engine = use_auto_engine;
        self
    }

    /// Override the deterministic `cauldrun-cluster` job seed.
    #[must_use]
    #[inline]
    pub const fn with_job_seed(mut self, job_seed: u64) -> Self {
        self.job_seed = job_seed;
        self
    }

    /// Override the full [`ClusterRoutingOptions`] (cost-tier policy, GPU requirement, straggler
    /// speculation, and [`WorkloadAffinity`]) used for [`PullCoordinator`] submission.
    #[must_use]
    #[inline]
    pub const fn with_routing(mut self, routing: ClusterRoutingOptions) -> Self {
        self.routing = routing;
        self
    }

    /// Set the hardware [`WorkloadAffinity`] (`MetalGpu`, `HipGpu`, `Sme2Matrix`, `Avx512Simd`,
    /// `MemoryBandwidth`, `InteractiveLowLatency`, or `Balanced`) for heterogeneous peer routing.
    #[must_use]
    #[inline]
    pub const fn with_workload_affinity(mut self, affinity: WorkloadAffinity) -> Self {
        self.routing = self.routing.with_affinity(affinity);
        self
    }

    /// Derive a recommended [`WorkloadAffinity`] for a 3D distributed FFT of shape `(nx, ny, nz)`
    /// and scalar precision `F`.
    ///
    /// - Large `f32` grids with `use_auto_engine` prefer `MetalGpu` / `HipGpu` (when active) or
    ///   `MemoryBandwidth`.
    /// - Large `f64` grids and transpose-heavy 3D pencil sweeps prefer `MemoryBandwidth`.
    /// - Smaller compute-dense grids prefer `Sme2Matrix` / `Avx512Simd` when present, else
    ///   `Balanced`.
    #[must_use]
    pub fn recommended_workload_affinity<F: DistributedScalar>(
        nx: usize,
        ny: usize,
        nz: usize,
        use_auto_engine: bool,
    ) -> WorkloadAffinity {
        let total = nx.saturating_mul(ny).saturating_mul(nz);
        let is_f64 = core::any::TypeId::of::<F>() == core::any::TypeId::of::<f64>();

        if use_auto_engine && !is_f64 && total >= 65_536 {
            if SpectralEngine::metal_available() {
                return WorkloadAffinity::MetalGpu;
            }
            if SpectralEngine::hip_available() {
                return WorkloadAffinity::HipGpu;
            }
            return WorkloadAffinity::MemoryBandwidth;
        }

        if total >= 16_384 {
            return WorkloadAffinity::MemoryBandwidth;
        }

        let hw = SpectralEngine::host_hardware_wisdom();
        if hw.fingerprint.has_sme2 {
            WorkloadAffinity::Sme2Matrix
        } else if hw.fingerprint.has_avx512 {
            WorkloadAffinity::Avx512Simd
        } else {
            WorkloadAffinity::Balanced
        }
    }
}

/// Telemetry returned after a distributed 3D FFT execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributedStats {
    /// Number of distributed compute phases executed (`2` for Slab, `3` for Pencil/RFFT3D).
    pub phases: usize,

    /// Total remote chunks dispatched across all phases.
    pub total_chunks: usize,

    /// Total automatic chunk retries performed by `cauldrun-cluster`.
    pub retries: u32,

    /// Total wire payload bytes transferred (outbound + inbound).
    pub bytes_transferred: usize,

    /// Number of live workers connected during execution.
    pub worker_count: usize,
}

// ============================================================================
// Binary Encoding / Decoding Helpers
// ============================================================================

fn validate_dims_and_decomposition(
    nx: usize,
    ny: usize,
    nz: usize,
    cfg: DistributedFftConfig,
) -> Result<(), DistributedFftError> {
    if nx == 0 || ny == 0 || nz == 0 {
        return Err(FftError::ZeroLength.into());
    }

    nx.checked_mul(ny)
        .and_then(|plane| plane.checked_mul(nz))
        .ok_or(FftError::SizeOverflow)?;

    match cfg.decomposition {
        DistributedDecomposition::Slab { num_slabs: 0 } => Err(FftError::InvalidParameter {
            message: "DistributedDecomposition::Slab num_slabs must be >= 1".into(),
        }
        .into()),
        DistributedDecomposition::Pencil { px, py } if px == 0 || py == 0 => {
            Err(FftError::InvalidParameter {
                message: "DistributedDecomposition::Pencil px and py must both be >= 1".into(),
            }
            .into())
        }
        _ => Ok(()),
    }
}

fn encode_header(
    kind: u8,
    dir: WireDir,
    use_auto: bool,
    dim_a: usize,
    dim_b: usize,
    batch: usize,
    payload_bytes: usize,
) -> Result<Vec<u8>, DistributedFftError> {
    let dim_a_u32 = u32::try_from(dim_a).map_err(|_| DistributedFftError::Protocol {
        message: format!("FF3D header dim_a ({dim_a}) exceeds u32 wire limit"),
    })?;
    let dim_b_u32 = u32::try_from(dim_b).map_err(|_| DistributedFftError::Protocol {
        message: format!("FF3D header dim_b ({dim_b}) exceeds u32 wire limit"),
    })?;
    let batch_u32 = u32::try_from(batch).map_err(|_| DistributedFftError::Protocol {
        message: format!("FF3D header batch ({batch}) exceeds u32 wire limit"),
    })?;
    let payload_u32 = u32::try_from(payload_bytes).map_err(|_| DistributedFftError::Protocol {
        message: format!("FF3D header payload_bytes ({payload_bytes}) exceeds u32 wire limit"),
    })?;

    let total_bytes = HEADER_BYTES
        .checked_add(payload_bytes)
        .ok_or(FftError::SizeOverflow)?;
    let mut out = Vec::with_capacity(total_bytes);

    out.extend_from_slice(&MAGIC);
    out.push(kind);
    out.push(dir as u8);
    out.push(u8::from(use_auto));
    out.push(0);
    out.extend_from_slice(&dim_a_u32.to_le_bytes());
    out.extend_from_slice(&dim_b_u32.to_le_bytes());
    out.extend_from_slice(&batch_u32.to_le_bytes());
    out.extend_from_slice(&payload_u32.to_le_bytes());
    Ok(out)
}

fn validate_chunk_bytes<'a>(
    chunk_id: u64,
    expected_cid: u64,
    payload: &'a [u8],
    expected_elems: usize,
    elem_bytes: usize,
    label: &str,
) -> Result<&'a [u8], DistributedFftError> {
    if chunk_id != expected_cid {
        return Err(DistributedFftError::Protocol {
            message: format!("unexpected chunk id: expected {expected_cid}, got {chunk_id}"),
        });
    }

    let expected_bytes = expected_elems
        .checked_mul(elem_bytes)
        .ok_or(FftError::SizeOverflow)?;

    if payload.len() != expected_bytes {
        return Err(DistributedFftError::Protocol {
            message: format!(
                "worker chunk {chunk_id} {label} byte length mismatch: expected {expected_bytes}, got {}",
                payload.len()
            ),
        });
    }

    Ok(payload)
}

struct DecodedHeader<'a> {
    kind: TaskKind,
    dir: WireDir,
    use_auto: bool,
    dim_a: usize,
    dim_b: usize,
    batch: usize,
    body: &'a [u8],
}

fn decode_header(payload: &[u8]) -> Result<DecodedHeader<'_>, String> {
    if payload.len() < HEADER_BYTES {
        return Err(format!(
            "FF3D chunk too short: {} < {HEADER_BYTES}",
            payload.len()
        ));
    }

    if payload[0..4] != MAGIC {
        return Err("FF3D chunk magic mismatch".into());
    }

    let kind = TaskKind::from_u8(payload[4])?;
    let dir = WireDir::from_u8(payload[5])?;
    let use_auto = payload[6] != 0;
    let dim_a = u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]) as usize;
    let dim_b = u32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]) as usize;
    let batch = u32::from_le_bytes([payload[16], payload[17], payload[18], payload[19]]) as usize;
    let expected_bytes =
        u32::from_le_bytes([payload[20], payload[21], payload[22], payload[23]]) as usize;
    let body = &payload[HEADER_BYTES..];

    if body.len() != expected_bytes {
        return Err(format!(
            "FF3D payload length mismatch: got {}, header expected {expected_bytes}",
            body.len()
        ));
    }

    Ok(DecodedHeader {
        kind,
        dir,
        use_auto,
        dim_a,
        dim_b,
        batch,
        body,
    })
}

fn encode_complex_f64(data: &[Complex<f64>], dst: &mut Vec<u8>) {
    for &c in data {
        dst.extend_from_slice(&c.re.to_le_bytes());
        dst.extend_from_slice(&c.im.to_le_bytes());
    }
}

fn decode_complex_f64(bytes: &[u8]) -> Result<Vec<Complex<f64>>, String> {
    if !bytes.len().is_multiple_of(16) {
        return Err(format!(
            "Complex<f64> payload length {} not divisible by 16",
            bytes.len()
        ));
    }

    let mut out = Vec::with_capacity(bytes.len() / 16);

    for chunk in bytes.as_chunks::<16>().0 {
        let re = f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let im = f64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        out.push(Complex::new(re, im));
    }

    Ok(out)
}

fn encode_complex_f32(data: &[Complex<f32>], dst: &mut Vec<u8>) {
    for &c in data {
        dst.extend_from_slice(&c.re.to_le_bytes());
        dst.extend_from_slice(&c.im.to_le_bytes());
    }
}

fn decode_complex_f32(bytes: &[u8]) -> Result<Vec<Complex<f32>>, String> {
    if !bytes.len().is_multiple_of(8) {
        return Err(format!(
            "Complex<f32> payload length {} not divisible by 8",
            bytes.len()
        ));
    }

    let mut out = Vec::with_capacity(bytes.len() / 8);

    for chunk in bytes.as_chunks::<8>().0 {
        let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        out.push(Complex::new(re, im));
    }

    Ok(out)
}

fn encode_real_f64(data: &[f64], dst: &mut Vec<u8>) {
    for &v in data {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn decode_real_f64(bytes: &[u8]) -> Result<Vec<f64>, String> {
    if !bytes.len().is_multiple_of(8) {
        return Err(format!(
            "f64 payload length {} not divisible by 8",
            bytes.len()
        ));
    }

    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect())
}

fn encode_real_f32(data: &[f32], dst: &mut Vec<u8>) {
    for &v in data {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

fn decode_real_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "f32 payload length {} not divisible by 4",
            bytes.len()
        ));
    }

    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

// ============================================================================
// Worker-Side Bounded LRU Plan & Thread-Local Workspace Cache
// ============================================================================

const WORKER_PLAN_CACHE_CAP: usize = 32;

struct BoundedLru<K, V> {
    entries: Vec<(K, V)>,
}

impl<K: Eq + Copy, V: Clone> BoundedLru<K, V> {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn get(&mut self, key: K) -> Option<V> {
        let pos = self.entries.iter().position(|(k, _)| *k == key)?;

        if pos != 0 {
            let entry = self.entries.remove(pos);
            self.entries.insert(0, entry);
        }

        Some(self.entries[0].1.clone())
    }

    fn insert(&mut self, key: K, val: V) {
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.entries.remove(pos);
        } else if self.entries.len() >= WORKER_PLAN_CACHE_CAP {
            self.entries.pop();
        }

        self.entries.insert(0, (key, val));
    }
}

struct WorkerPlanCache {
    fft1d_f64: BoundedLru<(usize, usize, bool), Arc<AutoFftPlan<f64>>>,
    fft1d_f32: BoundedLru<(usize, usize, bool), Arc<AutoFftPlan<f32>>>,
    fft2d_f64: BoundedLru<(usize, usize, bool), Arc<AutoFftPlan2D<f64>>>,
    fft2d_f32: BoundedLru<(usize, usize, bool), Arc<AutoFftPlan2D<f32>>>,
    rfft1d_f64: BoundedLru<(usize, usize, bool), Arc<AutoRfftPlan<f64>>>,
    rfft1d_f32: BoundedLru<(usize, usize, bool), Arc<AutoRfftPlan<f32>>>,
}

impl WorkerPlanCache {
    fn global() -> &'static Mutex<Self> {
        static CACHE: OnceLock<Mutex<WorkerPlanCache>> = OnceLock::new();
        CACHE.get_or_init(|| {
            Mutex::new(Self {
                fft1d_f64: BoundedLru::new(),
                fft1d_f32: BoundedLru::new(),
                fft2d_f64: BoundedLru::new(),
                fft2d_f32: BoundedLru::new(),
                rfft1d_f64: BoundedLru::new(),
                rfft1d_f32: BoundedLru::new(),
            })
        })
    }
}

thread_local! {
    static WORKER_WORKSPACE: RefCell<AutoWorkspace> = RefCell::new(AutoWorkspace::new());
}

fn worker_engine(use_auto: bool) -> SpectralEngine {
    if use_auto {
        SpectralEngine::new()
    } else {
        SpectralEngine::with_policy(AutoPolicy::ForceCpu)
    }
}

#[inline]
fn wire_dir_to_fft(dir: WireDir) -> (Direction, Normalization) {
    match dir {
        WireDir::Forward => (Direction::Forward, Normalization::Unnormalized),
        WireDir::Inverse => (Direction::Inverse, Normalization::Unnormalized),
        WireDir::InverseNormalized => (Direction::Inverse, Normalization::Normalized),
    }
}

fn cached_fft_1d_f64(
    n: usize,
    batch: usize,
    use_auto: bool,
) -> Result<Arc<AutoFftPlan<f64>>, String> {
    let key = (n, batch, use_auto);
    let cache = WorkerPlanCache::global();

    if let Ok(mut guard) = cache.lock()
        && let Some(plan) = guard.fft1d_f64.get(key)
    {
        return Ok(plan);
    }

    let engine = worker_engine(use_auto);
    let plan = Arc::new(
        AutoFftPlan::<f64>::with_batch_hint(n, batch, &engine).map_err(|e| e.to_string())?,
    );

    if let Ok(mut guard) = cache.lock() {
        guard.fft1d_f64.insert(key, Arc::clone(&plan));
    }

    Ok(plan)
}

fn cached_fft_1d_f32(
    n: usize,
    batch: usize,
    use_auto: bool,
) -> Result<Arc<AutoFftPlan<f32>>, String> {
    let key = (n, batch, use_auto);
    let cache = WorkerPlanCache::global();

    if let Ok(mut guard) = cache.lock()
        && let Some(plan) = guard.fft1d_f32.get(key)
    {
        return Ok(plan);
    }

    let engine = worker_engine(use_auto);
    let plan = Arc::new(
        AutoFftPlan::<f32>::with_batch_hint(n, batch, &engine).map_err(|e| e.to_string())?,
    );

    if let Ok(mut guard) = cache.lock() {
        guard.fft1d_f32.insert(key, Arc::clone(&plan));
    }

    Ok(plan)
}

fn cached_fft_2d_f64(
    nx: usize,
    ny: usize,
    use_auto: bool,
) -> Result<Arc<AutoFftPlan2D<f64>>, String> {
    let key = (nx, ny, use_auto);
    let cache = WorkerPlanCache::global();

    if let Ok(mut guard) = cache.lock()
        && let Some(plan) = guard.fft2d_f64.get(key)
    {
        return Ok(plan);
    }

    let engine = worker_engine(use_auto);
    let plan = Arc::new(AutoFftPlan2D::<f64>::new(nx, ny, &engine).map_err(|e| e.to_string())?);

    if let Ok(mut guard) = cache.lock() {
        guard.fft2d_f64.insert(key, Arc::clone(&plan));
    }

    Ok(plan)
}

fn cached_fft_2d_f32(
    nx: usize,
    ny: usize,
    use_auto: bool,
) -> Result<Arc<AutoFftPlan2D<f32>>, String> {
    let key = (nx, ny, use_auto);
    let cache = WorkerPlanCache::global();

    if let Ok(mut guard) = cache.lock()
        && let Some(plan) = guard.fft2d_f32.get(key)
    {
        return Ok(plan);
    }

    let engine = worker_engine(use_auto);
    let plan = Arc::new(AutoFftPlan2D::<f32>::new(nx, ny, &engine).map_err(|e| e.to_string())?);

    if let Ok(mut guard) = cache.lock() {
        guard.fft2d_f32.insert(key, Arc::clone(&plan));
    }

    Ok(plan)
}

fn cached_rfft_1d_f64(
    n: usize,
    batch: usize,
    use_auto: bool,
) -> Result<Arc<AutoRfftPlan<f64>>, String> {
    let key = (n, batch, use_auto);
    let cache = WorkerPlanCache::global();

    if let Ok(mut guard) = cache.lock()
        && let Some(plan) = guard.rfft1d_f64.get(key)
    {
        return Ok(plan);
    }

    let engine = worker_engine(use_auto);
    let plan = Arc::new(
        AutoRfftPlan::<f64>::with_batch_hint(n, batch, &engine).map_err(|e| e.to_string())?,
    );

    if let Ok(mut guard) = cache.lock() {
        guard.rfft1d_f64.insert(key, Arc::clone(&plan));
    }

    Ok(plan)
}

fn cached_rfft_1d_f32(
    n: usize,
    batch: usize,
    use_auto: bool,
) -> Result<Arc<AutoRfftPlan<f32>>, String> {
    let key = (n, batch, use_auto);
    let cache = WorkerPlanCache::global();

    if let Ok(mut guard) = cache.lock()
        && let Some(plan) = guard.rfft1d_f32.get(key)
    {
        return Ok(plan);
    }

    let engine = worker_engine(use_auto);
    let plan = Arc::new(
        AutoRfftPlan::<f32>::with_batch_hint(n, batch, &engine).map_err(|e| e.to_string())?,
    );

    if let Ok(mut guard) = cache.lock() {
        guard.rfft1d_f32.insert(key, Arc::clone(&plan));
    }

    Ok(plan)
}

// ============================================================================
// Worker-Side Execution Handler
// ============================================================================

fn execute_batch_1d<F: AutoScalar>(
    ctx: &RemoteChunkContext<'_>,
    data: &mut [Complex<F>],
    n: usize,
    batch: usize,
    dir: WireDir,
    plan: &AutoFftPlan<F>,
) -> Result<(), String> {
    if data.len() != n * batch {
        return Err(format!(
            "1D batch size mismatch: got {}, expected {} * {}",
            data.len(),
            n,
            batch
        ));
    }

    if ctx.is_cancelled() {
        return Err("cancelled".into());
    }

    let (direction, normalization) = wire_dir_to_fft(dir);
    WORKER_WORKSPACE.with(|cell| {
        let mut ws = cell.borrow_mut();
        plan.process_batch_with(data, direction, normalization, &mut ws)
            .map_err(|e| e.to_string())
    })
}

fn execute_batch_2d<F: AutoScalar>(
    ctx: &RemoteChunkContext<'_>,
    data: &mut [Complex<F>],
    nx: usize,
    ny: usize,
    batch: usize,
    dir: WireDir,
    plan: &AutoFftPlan2D<F>,
) -> Result<(), String> {
    let plane = nx * ny;

    if data.len() != plane * batch {
        return Err(format!(
            "2D slab size mismatch: got {}, expected {} * {} * {}",
            data.len(),
            nx,
            ny,
            batch
        ));
    }

    if ctx.is_cancelled() {
        return Err("cancelled".into());
    }

    let (direction, normalization) = wire_dir_to_fft(dir);
    WORKER_WORKSPACE.with(|cell| {
        let mut ws = cell.borrow_mut();
        plan.process_batch_with(data, direction, normalization, &mut ws)
            .map_err(|e| e.to_string())
    })
}

fn handle_fft_chunk(ctx: &RemoteChunkContext<'_>, payload: &[u8]) -> Result<Vec<u8>, String> {
    let DecodedHeader {
        kind,
        dir,
        use_auto,
        dim_a,
        dim_b,
        batch,
        body,
    } = decode_header(payload)?;

    match kind {
        TaskKind::ComplexF64Batch1D => {
            let mut data = decode_complex_f64(body)?;
            let plan = cached_fft_1d_f64(dim_a, batch, use_auto)?;
            execute_batch_1d(ctx, &mut data, dim_a, batch, dir, &plan)?;
            let mut out = Vec::with_capacity(data.len() * 16);
            encode_complex_f64(&data, &mut out);
            Ok(out)
        }
        TaskKind::ComplexF32Batch1D => {
            let mut data = decode_complex_f32(body)?;
            let plan = cached_fft_1d_f32(dim_a, batch, use_auto)?;
            execute_batch_1d(ctx, &mut data, dim_a, batch, dir, &plan)?;
            let mut out = Vec::with_capacity(data.len() * 8);
            encode_complex_f32(&data, &mut out);
            Ok(out)
        }
        TaskKind::ComplexF64Batch2D => {
            let mut data = decode_complex_f64(body)?;
            let plan = cached_fft_2d_f64(dim_a, dim_b, use_auto)?;
            execute_batch_2d(ctx, &mut data, dim_a, dim_b, batch, dir, &plan)?;
            let mut out = Vec::with_capacity(data.len() * 16);
            encode_complex_f64(&data, &mut out);
            Ok(out)
        }
        TaskKind::ComplexF32Batch2D => {
            let mut data = decode_complex_f32(body)?;
            let plan = cached_fft_2d_f32(dim_a, dim_b, use_auto)?;
            execute_batch_2d(ctx, &mut data, dim_a, dim_b, batch, dir, &plan)?;
            let mut out = Vec::with_capacity(data.len() * 8);
            encode_complex_f32(&data, &mut out);
            Ok(out)
        }
        TaskKind::RealF64R2CBatch1D => {
            if ctx.is_cancelled() {
                return Err("cancelled".into());
            }
            let real = decode_real_f64(body)?;
            let plan = cached_rfft_1d_f64(dim_a, batch, use_auto)?;
            let spec_len = plan.spectrum_len();
            let mut spec = vec![Complex::new(0.0, 0.0); batch * spec_len];
            WORKER_WORKSPACE.with(|cell| {
                let mut ws = cell.borrow_mut();
                plan.forward_batch_with(&real, &mut spec, &mut ws)
                    .map_err(|e| e.to_string())
            })?;
            let mut out = Vec::with_capacity(spec.len() * 16);
            encode_complex_f64(&spec, &mut out);
            Ok(out)
        }
        TaskKind::RealF32R2CBatch1D => {
            if ctx.is_cancelled() {
                return Err("cancelled".into());
            }
            let real = decode_real_f32(body)?;
            let plan = cached_rfft_1d_f32(dim_a, batch, use_auto)?;
            let spec_len = plan.spectrum_len();
            let mut spec = vec![Complex::new(0.0_f32, 0.0_f32); batch * spec_len];
            WORKER_WORKSPACE.with(|cell| {
                let mut ws = cell.borrow_mut();
                plan.forward_batch_with(&real, &mut spec, &mut ws)
                    .map_err(|e| e.to_string())
            })?;
            let mut out = Vec::with_capacity(spec.len() * 8);
            encode_complex_f32(&spec, &mut out);
            Ok(out)
        }
        TaskKind::RealF64C2RBatch1D => {
            if ctx.is_cancelled() {
                return Err("cancelled".into());
            }
            let spec = decode_complex_f64(body)?;
            let plan = cached_rfft_1d_f64(dim_a, batch, use_auto)?;
            let (_, norm) = wire_dir_to_fft(dir);
            let mut real_out = vec![0.0_f64; batch * dim_a];
            WORKER_WORKSPACE.with(|cell| {
                let mut ws = cell.borrow_mut();
                plan.inverse_batch_with(&spec, &mut real_out, norm, &mut ws)
                    .map_err(|e| e.to_string())
            })?;
            let mut out = Vec::with_capacity(real_out.len() * 8);
            encode_real_f64(&real_out, &mut out);
            Ok(out)
        }
        TaskKind::RealF32C2RBatch1D => {
            if ctx.is_cancelled() {
                return Err("cancelled".into());
            }
            let spec = decode_complex_f32(body)?;
            let plan = cached_rfft_1d_f32(dim_a, batch, use_auto)?;
            let (_, norm) = wire_dir_to_fft(dir);
            let mut real_out = vec![0.0_f32; batch * dim_a];
            WORKER_WORKSPACE.with(|cell| {
                let mut ws = cell.borrow_mut();
                plan.inverse_batch_with(&spec, &mut real_out, norm, &mut ws)
                    .map_err(|e| e.to_string())
            })?;
            let mut out = Vec::with_capacity(real_out.len() * 4);
            encode_real_f32(&real_out, &mut out);
            Ok(out)
        }
    }
}

// ============================================================================
// Distributed FFT Worker Node
// ============================================================================

/// Build a [`PeerHardwareSummary`] describing the local host from its process-cached
/// [`HardwareWisdom`] calibration and live Apple Metal / AMD HIP availability.
#[must_use]
pub fn local_peer_hardware_summary() -> PeerHardwareSummary {
    let wisdom = SpectralEngine::host_hardware_wisdom();
    let has_metal = SpectralEngine::metal_available();
    let has_hip = SpectralEngine::hip_available();

    PeerHardwareSummary::from_hardware_wisdom(wisdom, has_metal, has_hip)
}

fn build_worker_capabilities(
    hostname: impl Into<String>,
    summary: Option<PeerHardwareSummary>,
) -> WorkerCapabilities {
    let effective = summary.unwrap_or_else(local_peer_hardware_summary);
    WorkerCapabilities::detect_local(hostname).with_hardware_summary(&effective)
}

/// Remote worker node executing distributed 1D pencil and 2D slab FFT chunks over
/// `cauldrun-cluster`.
pub struct DistributedFftWorker {
    inner: ClusterWorker,
}

impl DistributedFftWorker {
    /// Bind a distributed FFT worker on `addr` (pass `127.0.0.1:0` for an ephemeral loopback port)
    /// advertising local CPU/Metal/HIP capabilities and calibrated [`PeerHardwareSummary`].
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Cluster`] if TCP socket binding fails.
    pub fn bind(
        addr: SocketAddr,
        hostname: impl Into<String>,
    ) -> Result<Self, DistributedFftError> {
        Self::bind_with_hardware_summary(addr, hostname, local_peer_hardware_summary())
    }

    /// Bind a distributed FFT worker advertising an explicit [`PeerHardwareSummary`] for
    /// heterogeneous [`WorkloadAffinity`] routing.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Cluster`] if TCP socket binding fails.
    pub fn bind_with_hardware_summary(
        addr: SocketAddr,
        hostname: impl Into<String>,
        summary: PeerHardwareSummary,
    ) -> Result<Self, DistributedFftError> {
        let caps = build_worker_capabilities(hostname, Some(summary));
        let blobs = Arc::new(BlobStore::in_memory());
        let inner = ClusterWorker::bind(addr, caps, blobs, handle_fft_chunk)?;

        Ok(Self { inner })
    }

    /// Bind a distributed FFT worker advertising capabilities derived from `wisdom`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Cluster`] if TCP socket binding fails.
    pub fn bind_with_hardware_wisdom(
        addr: SocketAddr,
        hostname: impl Into<String>,
        wisdom: &HardwareWisdom,
    ) -> Result<Self, DistributedFftError> {
        let caps = WorkerCapabilities::detect_local(hostname).with_hardware_wisdom(wisdom);
        let blobs = Arc::new(BlobStore::in_memory());
        let inner = ClusterWorker::bind(addr, caps, blobs, handle_fft_chunk)?;

        Ok(Self { inner })
    }

    /// Dial a TLS 1.3 mTLS [`PullCoordinator`] outbound as an attested distributed FFT
    /// [`PullWorker`] advertising calibrated [`PeerHardwareSummary`] telemetry (`summary`, or
    /// [`local_peer_hardware_summary`] when `None`).
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Cluster`] if TCP connection, TLS 1.3 mTLS handshake, or
    /// coordinator registration fails.
    pub fn connect_pull(
        coordinator_addr: SocketAddr,
        identity: NodeTlsIdentity,
        hostname: impl Into<String>,
        summary: Option<PeerHardwareSummary>,
        polite: PoliteWorkstationConfig,
    ) -> Result<PullWorker, DistributedFftError> {
        let caps = build_worker_capabilities(hostname, summary);
        let blobs = Arc::new(BlobStore::in_memory());
        let worker = PullWorker::connect(
            coordinator_addr,
            identity,
            caps,
            blobs,
            polite,
            handle_fft_chunk,
        )?;

        Ok(worker)
    }

    /// Socket address this worker is listening on.
    #[must_use]
    #[inline]
    pub fn local_addr(&self) -> SocketAddr {
        self.inner.local_addr()
    }

    /// Gracefully shut down the worker listener and all active peer connections.
    pub fn shutdown(self) {
        self.inner.shutdown();
    }
}

enum ClusterTransport {
    Direct(ClusterClient),
    Pull {
        coordinator: Arc<PullCoordinator>,
        policies: Vec<ArtifactPolicy>,
        routing: ClusterRoutingOptions,
    },
}

impl ClusterTransport {
    fn submit_job(
        &self,
        job: &ClusterJob,
        cancel: &ClusterCancelToken,
    ) -> Result<ClusterJobReport, ClusterError> {
        match self {
            Self::Direct(client) => client.submit_job(job, cancel),
            Self::Pull {
                coordinator,
                policies,
                routing,
            } => coordinator.submit_job_with_routing(job, policies, routing, cancel, |_| {}),
        }
    }

    fn live_worker_count(&self) -> usize {
        match self {
            Self::Direct(client) => client.live_worker_count(),
            Self::Pull { coordinator, .. } => coordinator.live_worker_count(),
        }
    }

    fn worker_hardware_summaries(&self) -> Vec<Option<PeerHardwareSummary>> {
        match self {
            Self::Direct(client) => client
                .worker_capabilities()
                .into_iter()
                .map(|c| c.hardware_wisdom_summary())
                .collect(),
            Self::Pull { coordinator, .. } => coordinator
                .connected_workers()
                .into_iter()
                .map(|(_, c)| c.hardware_wisdom_summary())
                .collect(),
        }
    }
}

// ============================================================================
// Scalar Wire Codec Trait (Sealed for `f32` / `f64`)
// ============================================================================

mod sealed {
    use super::TaskKind;

    pub trait DistributedSealed {
        const KIND_1D: u8;
        const KIND_2D: u8;
        const KIND_R2C: u8;
        const KIND_C2R: u8;
    }

    impl DistributedSealed for f32 {
        const KIND_1D: u8 = TaskKind::ComplexF32Batch1D as u8;
        const KIND_2D: u8 = TaskKind::ComplexF32Batch2D as u8;
        const KIND_R2C: u8 = TaskKind::RealF32R2CBatch1D as u8;
        const KIND_C2R: u8 = TaskKind::RealF32C2RBatch1D as u8;
    }

    impl DistributedSealed for f64 {
        const KIND_1D: u8 = TaskKind::ComplexF64Batch1D as u8;
        const KIND_2D: u8 = TaskKind::ComplexF64Batch2D as u8;
        const KIND_R2C: u8 = TaskKind::RealF64R2CBatch1D as u8;
        const KIND_C2R: u8 = TaskKind::RealF64C2RBatch1D as u8;
    }
}

/// Scalar precision (`f32` or `f64`) supported by [`DistributedFftPlan3D`] and
/// [`DistributedRfftPlan3D`].
pub trait DistributedScalar: Float + AutoScalar + sealed::DistributedSealed {
    #[doc(hidden)]
    const WIRE_COMPLEX_BYTES: usize;
    #[doc(hidden)]
    const WIRE_REAL_BYTES: usize;

    #[doc(hidden)]
    fn encode_complex(slice: &[Complex<Self>], dst: &mut Vec<u8>);
    #[doc(hidden)]
    fn encode_one_complex(val: Complex<Self>, dst: &mut Vec<u8>);
    #[doc(hidden)]
    fn decode_complex_at(bytes: &[u8], idx: usize) -> Complex<Self>;
    #[doc(hidden)]
    fn decode_complex_into(bytes: &[u8], dst: &mut [Complex<Self>]);
    #[doc(hidden)]
    fn encode_real(slice: &[Self], dst: &mut Vec<u8>);
    #[doc(hidden)]
    fn decode_real_into(bytes: &[u8], dst: &mut [Self]);
}

impl DistributedScalar for f64 {
    const WIRE_COMPLEX_BYTES: usize = 16;
    const WIRE_REAL_BYTES: usize = 8;

    fn encode_complex(slice: &[Complex<Self>], dst: &mut Vec<u8>) {
        encode_complex_f64(slice, dst);
    }

    #[inline]
    fn encode_one_complex(val: Complex<Self>, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&val.re.to_le_bytes());
        dst.extend_from_slice(&val.im.to_le_bytes());
    }

    #[inline]
    fn decode_complex_at(bytes: &[u8], idx: usize) -> Complex<Self> {
        let b = &bytes[idx * 16..(idx + 1) * 16];
        let re = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        let im = f64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        Complex::new(re, im)
    }

    fn decode_complex_into(bytes: &[u8], dst: &mut [Complex<Self>]) {
        for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<16>().0.iter()) {
            let re = f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let im = f64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            *slot = Complex::new(re, im);
        }
    }

    fn encode_real(slice: &[Self], dst: &mut Vec<u8>) {
        encode_real_f64(slice, dst);
    }

    fn decode_real_into(bytes: &[u8], dst: &mut [Self]) {
        for (slot, &chunk) in dst.iter_mut().zip(bytes.as_chunks::<8>().0.iter()) {
            *slot = f64::from_le_bytes(chunk);
        }
    }
}

impl DistributedScalar for f32 {
    const WIRE_COMPLEX_BYTES: usize = 8;
    const WIRE_REAL_BYTES: usize = 4;

    fn encode_complex(slice: &[Complex<Self>], dst: &mut Vec<u8>) {
        encode_complex_f32(slice, dst);
    }

    #[inline]
    fn encode_one_complex(val: Complex<Self>, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&val.re.to_le_bytes());
        dst.extend_from_slice(&val.im.to_le_bytes());
    }

    #[inline]
    fn decode_complex_at(bytes: &[u8], idx: usize) -> Complex<Self> {
        let b = &bytes[idx * 8..(idx + 1) * 8];
        let re = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let im = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        Complex::new(re, im)
    }

    fn decode_complex_into(bytes: &[u8], dst: &mut [Complex<Self>]) {
        for (slot, chunk) in dst.iter_mut().zip(bytes.as_chunks::<8>().0.iter()) {
            let re = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let im = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            *slot = Complex::new(re, im);
        }
    }

    fn encode_real(slice: &[Self], dst: &mut Vec<u8>) {
        encode_real_f32(slice, dst);
    }

    fn decode_real_into(bytes: &[u8], dst: &mut [Self]) {
        for (slot, &chunk) in dst.iter_mut().zip(bytes.as_chunks::<4>().0.iter()) {
            *slot = f32::from_le_bytes(chunk);
        }
    }
}

// ============================================================================
// Distributed 3D Complex FFT Plan (Slab & Pencil Decompositions)
// ============================================================================

/// Distributed 3D complex FFT plan executing overlapped transpose-and-transform phases across
/// `cauldrun-cluster` worker nodes (`Slab` or 2D `Pencil` decomposition).
///
/// Tensor layout is standard row-major `[x][y][z]` (`index = (x * ny + y) * nz + z`), matching
/// [`furrier_core::FftPlan3D`] and [`crate::auto::AutoFftPlan3D`] to `< 1e-12` (`f64`).
pub struct DistributedFftPlan3D<F: DistributedScalar> {
    nx: usize,
    ny: usize,
    nz: usize,
    cfg: DistributedFftConfig,
    transport: ClusterTransport,
    _marker: std::marker::PhantomData<F>,
}

impl<F: DistributedScalar> DistributedFftPlan3D<F> {
    /// Connect to `worker_addrs` and construct a distributed 3D complex FFT plan for shape
    /// `(nx, ny, nz)`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if any dimension is `0` or decomposition parameters
    /// are `0`, or [`DistributedFftError::Cluster`] if connecting to all workers fails.
    pub fn connect(
        nx: usize,
        ny: usize,
        nz: usize,
        worker_addrs: &[SocketAddr],
        cfg: DistributedFftConfig,
    ) -> Result<Self, DistributedFftError> {
        validate_dims_and_decomposition(nx, ny, nz, cfg)?;

        let client = ClusterClient::connect(worker_addrs)?;

        Ok(Self {
            nx,
            ny,
            nz,
            cfg,
            transport: ClusterTransport::Direct(client),
            _marker: std::marker::PhantomData,
        })
    }

    /// Construct a distributed 3D complex FFT plan submitting Slab/Pencil phases through a
    /// TLS 1.3 mTLS [`PullCoordinator`] using `cfg.routing` ([`ClusterRoutingOptions`] +
    /// [`WorkloadAffinity`]) and `policies`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if any dimension or decomposition parameter is `0`.
    pub fn with_pull_coordinator(
        nx: usize,
        ny: usize,
        nz: usize,
        coordinator: Arc<PullCoordinator>,
        policies: Vec<ArtifactPolicy>,
        cfg: DistributedFftConfig,
    ) -> Result<Self, DistributedFftError> {
        validate_dims_and_decomposition(nx, ny, nz, cfg)?;

        Ok(Self {
            nx,
            ny,
            nz,
            cfg,
            transport: ClusterTransport::Pull {
                coordinator,
                policies,
                routing: cfg.routing,
            },
            _marker: std::marker::PhantomData,
        })
    }

    /// Grid shape `(nx, ny, nz)`.
    #[must_use]
    #[inline]
    pub const fn shape(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Active [`ClusterRoutingOptions`] (including [`WorkloadAffinity`]) configured for this plan.
    #[must_use]
    #[inline]
    pub const fn routing(&self) -> ClusterRoutingOptions {
        self.cfg.routing
    }

    /// Snapshot the advertised [`PeerHardwareSummary`] telemetry of all currently live workers.
    #[must_use]
    pub fn worker_hardware_summaries(&self) -> Vec<Option<PeerHardwareSummary>> {
        self.transport.worker_hardware_summaries()
    }

    /// Number of live workers currently connected.
    #[must_use]
    #[inline]
    pub fn live_worker_count(&self) -> usize {
        self.transport.live_worker_count()
    }

    /// Execute a distributed 3D forward FFT in place on row-major `[nx][ny][nz]` `data`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] on length mismatch, network error, or worker failure.
    pub fn forward(
        &self,
        data: &mut [Complex<F>],
    ) -> Result<DistributedStats, DistributedFftError> {
        self.process_with_cancel(data, Direction::Forward, false, &ClusterCancelToken::none())
    }

    /// Execute an unnormalized distributed 3D inverse FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] on length mismatch, network error, or worker failure.
    pub fn inverse(
        &self,
        data: &mut [Complex<F>],
    ) -> Result<DistributedStats, DistributedFftError> {
        self.process_with_cancel(data, Direction::Inverse, false, &ClusterCancelToken::none())
    }

    /// Execute a normalized (`1 / (nx * ny * nz)`) distributed 3D inverse FFT in place.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] on length mismatch, network error, or worker failure.
    pub fn inverse_normalized(
        &self,
        data: &mut [Complex<F>],
    ) -> Result<DistributedStats, DistributedFftError> {
        self.process_with_cancel(data, Direction::Inverse, true, &ClusterCancelToken::none())
    }

    /// Execute a distributed 3D FFT in place with cooperative out-of-band cancellation.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] on length mismatch, cancellation, or worker failure.
    pub fn process_with_cancel(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        normalize: bool,
        cancel: &ClusterCancelToken,
    ) -> Result<DistributedStats, DistributedFftError> {
        let total = self.nx * self.ny * self.nz;

        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            }
            .into());
        }

        let wire_dir = match (direction, normalize) {
            (Direction::Forward, _) => WireDir::Forward,
            (Direction::Inverse, false) => WireDir::Inverse,
            (Direction::Inverse, true) => WireDir::InverseNormalized,
        };

        match self.cfg.decomposition {
            DistributedDecomposition::Slab { num_slabs } => {
                self.execute_slab(data, wire_dir, num_slabs, cancel)
            }
            DistributedDecomposition::Pencil { px, py } => {
                self.execute_pencil(data, wire_dir, px, py, cancel)
            }
        }
    }

    fn execute_slab(
        &self,
        data: &mut [Complex<F>],
        dir: WireDir,
        num_slabs: usize,
        cancel: &ClusterCancelToken,
    ) -> Result<DistributedStats, DistributedFftError> {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let plane = nx * ny;
        let mut total_chunks = 0_usize;
        let mut retries = 0_u32;
        let mut bytes_transferred = 0_usize;

        // Phase 1: Pack Z-slabs of 2D XY planes (shape [slab_z][nx][ny]) and run 2D FFTs remotely.
        let p1_chunks = num_slabs.clamp(1, nz);
        let z_ranges = partition_range(nz, p1_chunks);
        let mut specs = Vec::with_capacity(z_ranges.len());

        for (cid, &(z0, z1)) in z_ranges.iter().enumerate() {
            let batch_z = z1 - z0;
            let mut payload = encode_header(
                F::KIND_2D,
                dir,
                self.cfg.use_auto_engine,
                nx,
                ny,
                batch_z,
                batch_z * plane * F::WIRE_COMPLEX_BYTES,
            )?;

            for z in z0..z1 {
                for x in 0..nx {
                    for y in 0..ny {
                        F::encode_one_complex(data[(x * ny + y) * nz + z], &mut payload);
                    }
                }
            }

            bytes_transferred += payload.len();
            specs.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs.len();
        let rep1 = self
            .transport
            .submit_job(&ClusterJob::new(self.cfg.job_seed, specs), cancel)?;
        retries += rep1.retries;

        if rep1.results.len() != z_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "slab phase 1 chunk count mismatch: expected {}, got {}",
                    z_ranges.len(),
                    rep1.results.len()
                ),
            });
        }

        for (cid, (res, &(z0, z1))) in rep1.results.iter().zip(z_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (z1 - z0) * plane,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            let mut offset = 0_usize;

            for z in z0..z1 {
                for x in 0..nx {
                    for y in 0..ny {
                        data[(x * ny + y) * nz + z] = F::decode_complex_at(raw, offset);
                        offset += 1;
                    }
                }
            }
        }

        // Phase 2: All-to-all transpose completed in memory; now distribute Z-pencils across workers.
        let p2_chunks = num_slabs.clamp(1, plane);
        let xy_ranges = partition_range(plane, p2_chunks);
        let mut specs2 = Vec::with_capacity(xy_ranges.len());

        for (cid, &(xy0, xy1)) in xy_ranges.iter().enumerate() {
            let batch_xy = xy1 - xy0;
            let slice = &data[(xy0 * nz)..(xy1 * nz)];
            let mut payload = encode_header(
                F::KIND_1D,
                dir,
                self.cfg.use_auto_engine,
                nz,
                1,
                batch_xy,
                slice.len() * F::WIRE_COMPLEX_BYTES,
            )?;
            F::encode_complex(slice, &mut payload);
            bytes_transferred += payload.len();
            specs2.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs2.len();
        let rep2 = self.transport.submit_job(
            &ClusterJob::new(self.cfg.job_seed.wrapping_add(1), specs2),
            cancel,
        )?;
        retries += rep2.retries;

        if rep2.results.len() != xy_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "slab phase 2 chunk count mismatch: expected {}, got {}",
                    xy_ranges.len(),
                    rep2.results.len()
                ),
            });
        }

        for (cid, (res, &(xy0, xy1))) in rep2.results.iter().zip(xy_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (xy1 - xy0) * nz,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            F::decode_complex_into(raw, &mut data[(xy0 * nz)..(xy1 * nz)]);
        }

        Ok(DistributedStats {
            phases: 2,
            total_chunks,
            retries,
            bytes_transferred,
            worker_count: self.transport.live_worker_count(),
        })
    }

    fn execute_pencil(
        &self,
        data: &mut [Complex<F>],
        dir: WireDir,
        px: usize,
        py: usize,
        cancel: &ClusterCancelToken,
    ) -> Result<DistributedStats, DistributedFftError> {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let grid_chunks = px.saturating_mul(py).max(1);
        let mut total_chunks = 0_usize;
        let mut retries = 0_u32;
        let mut bytes_transferred = 0_usize;

        // Phase 1: X-pencils partitioned on the (Y, Z) processor grid.
        let y_ranges_1 = partition_range(ny, px.clamp(1, ny));
        let z_ranges_1 = partition_range(nz, py.clamp(1, nz));
        let mut p1_boxes = Vec::with_capacity(y_ranges_1.len() * z_ranges_1.len());
        let mut specs1 = Vec::new();

        for &(y0, y1) in &y_ranges_1 {
            for &(z0, z1) in &z_ranges_1 {
                let batch = (y1 - y0) * (z1 - z0);
                let mut payload = encode_header(
                    F::KIND_1D,
                    dir,
                    self.cfg.use_auto_engine,
                    nx,
                    1,
                    batch,
                    batch * nx * F::WIRE_COMPLEX_BYTES,
                )?;

                for y in y0..y1 {
                    for z in z0..z1 {
                        for x in 0..nx {
                            F::encode_one_complex(data[(x * ny + y) * nz + z], &mut payload);
                        }
                    }
                }

                bytes_transferred += payload.len();
                specs1.push(ChunkSpec::new(p1_boxes.len() as u64, payload));
                p1_boxes.push((y0, y1, z0, z1));
            }
        }

        total_chunks += specs1.len();
        let rep1 = self
            .transport
            .submit_job(&ClusterJob::new(self.cfg.job_seed, specs1), cancel)?;
        retries += rep1.retries;

        if rep1.results.len() != p1_boxes.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "pencil phase 1 chunk count mismatch: expected {}, got {}",
                    p1_boxes.len(),
                    rep1.results.len()
                ),
            });
        }

        for (cid, (res, &(y0, y1, z0, z1))) in rep1.results.iter().zip(p1_boxes.iter()).enumerate()
        {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (y1 - y0) * (z1 - z0) * nx,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            let mut offset = 0_usize;

            for y in y0..y1 {
                for z in z0..z1 {
                    for x in 0..nx {
                        data[(x * ny + y) * nz + z] = F::decode_complex_at(raw, offset);
                        offset += 1;
                    }
                }
            }
        }

        // Phase 2: Y-pencils partitioned on the (X, Z) processor grid.
        let x_ranges_2 = partition_range(nx, px.clamp(1, nx));
        let z_ranges_2 = partition_range(nz, py.clamp(1, nz));
        let mut p2_boxes = Vec::with_capacity(x_ranges_2.len() * z_ranges_2.len());
        let mut specs2 = Vec::new();

        for &(x0, x1) in &x_ranges_2 {
            for &(z0, z1) in &z_ranges_2 {
                let batch = (x1 - x0) * (z1 - z0);
                let mut payload = encode_header(
                    F::KIND_1D,
                    dir,
                    self.cfg.use_auto_engine,
                    ny,
                    1,
                    batch,
                    batch * ny * F::WIRE_COMPLEX_BYTES,
                )?;

                for x in x0..x1 {
                    for z in z0..z1 {
                        for y in 0..ny {
                            F::encode_one_complex(data[(x * ny + y) * nz + z], &mut payload);
                        }
                    }
                }

                bytes_transferred += payload.len();
                specs2.push(ChunkSpec::new(p2_boxes.len() as u64, payload));
                p2_boxes.push((x0, x1, z0, z1));
            }
        }

        total_chunks += specs2.len();
        let rep2 = self.transport.submit_job(
            &ClusterJob::new(self.cfg.job_seed.wrapping_add(1), specs2),
            cancel,
        )?;
        retries += rep2.retries;

        if rep2.results.len() != p2_boxes.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "pencil phase 2 chunk count mismatch: expected {}, got {}",
                    p2_boxes.len(),
                    rep2.results.len()
                ),
            });
        }

        for (cid, (res, &(x0, x1, z0, z1))) in rep2.results.iter().zip(p2_boxes.iter()).enumerate()
        {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (x1 - x0) * (z1 - z0) * ny,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            let mut offset = 0_usize;

            for x in x0..x1 {
                for z in z0..z1 {
                    for y in 0..ny {
                        data[(x * ny + y) * nz + z] = F::decode_complex_at(raw, offset);
                        offset += 1;
                    }
                }
            }
        }

        // Phase 3: Z-pencils partitioned on the (X, Y) processor grid (contiguous in memory!).
        let xy_ranges = partition_range(nx * ny, grid_chunks.clamp(1, nx * ny));
        let mut specs3 = Vec::with_capacity(xy_ranges.len());

        for (cid, &(xy0, xy1)) in xy_ranges.iter().enumerate() {
            let batch = xy1 - xy0;
            let slice = &data[(xy0 * nz)..(xy1 * nz)];
            let mut payload = encode_header(
                F::KIND_1D,
                dir,
                self.cfg.use_auto_engine,
                nz,
                1,
                batch,
                slice.len() * F::WIRE_COMPLEX_BYTES,
            )?;
            F::encode_complex(slice, &mut payload);
            bytes_transferred += payload.len();
            specs3.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs3.len();
        let rep3 = self.transport.submit_job(
            &ClusterJob::new(self.cfg.job_seed.wrapping_add(2), specs3),
            cancel,
        )?;
        retries += rep3.retries;

        if rep3.results.len() != xy_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "pencil phase 3 chunk count mismatch: expected {}, got {}",
                    xy_ranges.len(),
                    rep3.results.len()
                ),
            });
        }

        for (cid, (res, &(xy0, xy1))) in rep3.results.iter().zip(xy_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (xy1 - xy0) * nz,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            F::decode_complex_into(raw, &mut data[(xy0 * nz)..(xy1 * nz)]);
        }

        Ok(DistributedStats {
            phases: 3,
            total_chunks,
            retries,
            bytes_transferred,
            worker_count: self.transport.live_worker_count(),
        })
    }
}

// ============================================================================
// Distributed 3D Real-to-Complex / Complex-to-Real Pencil FFT Plan
// ============================================================================

/// Distributed 3D real-to-complex / complex-to-real pencil FFT plan over `cauldrun-cluster`.
///
/// Exploits Hermitian symmetry along the last axis `nz`, storing output spectra with shape
/// `[nx][ny][nz / 2 + 1]` matching [`furrier_core::RfftPlan3D`].
pub struct DistributedRfftPlan3D<F: DistributedScalar> {
    nx: usize,
    ny: usize,
    nz: usize,
    cfg: DistributedFftConfig,
    transport: ClusterTransport,
    _marker: std::marker::PhantomData<F>,
}

impl<F: DistributedScalar> DistributedRfftPlan3D<F> {
    /// Connect to `worker_addrs` and construct a distributed 3D RFFT plan for shape `(nx, ny, nz)`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if any dimension is `0`, or
    /// [`DistributedFftError::Cluster`] if worker connection fails.
    pub fn connect(
        nx: usize,
        ny: usize,
        nz: usize,
        worker_addrs: &[SocketAddr],
        cfg: DistributedFftConfig,
    ) -> Result<Self, DistributedFftError> {
        validate_dims_and_decomposition(nx, ny, nz, cfg)?;

        let client = ClusterClient::connect(worker_addrs)?;

        Ok(Self {
            nx,
            ny,
            nz,
            cfg,
            transport: ClusterTransport::Direct(client),
            _marker: std::marker::PhantomData,
        })
    }

    /// Construct a distributed 3D RFFT plan submitting phases through a TLS 1.3 mTLS
    /// [`PullCoordinator`] using `cfg.routing` ([`ClusterRoutingOptions`] + [`WorkloadAffinity`])
    /// and `policies`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if any dimension or decomposition parameter is `0`.
    pub fn with_pull_coordinator(
        nx: usize,
        ny: usize,
        nz: usize,
        coordinator: Arc<PullCoordinator>,
        policies: Vec<ArtifactPolicy>,
        cfg: DistributedFftConfig,
    ) -> Result<Self, DistributedFftError> {
        validate_dims_and_decomposition(nx, ny, nz, cfg)?;

        Ok(Self {
            nx,
            ny,
            nz,
            cfg,
            transport: ClusterTransport::Pull {
                coordinator,
                policies,
                routing: cfg.routing,
            },
            _marker: std::marker::PhantomData,
        })
    }

    /// Active [`ClusterRoutingOptions`] (including [`WorkloadAffinity`]) configured for this plan.
    #[must_use]
    #[inline]
    pub const fn routing(&self) -> ClusterRoutingOptions {
        self.cfg.routing
    }

    /// Snapshot the advertised [`PeerHardwareSummary`] telemetry of all currently live workers.
    #[must_use]
    pub fn worker_hardware_summaries(&self) -> Vec<Option<PeerHardwareSummary>> {
        self.transport.worker_hardware_summaries()
    }

    /// Hermitian spectrum length along the Z axis (`nz / 2 + 1`).
    #[must_use]
    #[inline]
    pub const fn spectrum_nz(&self) -> usize {
        self.nz / 2 + 1
    }

    /// Execute a distributed 3D real-to-complex FFT mapping row-major `[nx][ny][nz]` `input` into
    /// Hermitian row-major `[nx][ny][nz / 2 + 1]` `spectrum`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] on slice length mismatch or cluster execution error.
    pub fn forward(
        &self,
        input: &[F],
        spectrum: &mut [Complex<F>],
    ) -> Result<DistributedStats, DistributedFftError> {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let nz_spec = self.spectrum_nz();
        let expected_in = nx * ny * nz;
        let expected_out = nx * ny * nz_spec;

        if input.len() != expected_in {
            return Err(FftError::LengthMismatch {
                expected: expected_in,
                actual: input.len(),
            }
            .into());
        }

        if spectrum.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: spectrum.len(),
            }
            .into());
        }

        let cancel = ClusterCancelToken::none();
        let n_parts = self.partition_count();
        let mut total_chunks = 0_usize;
        let mut retries = 0_u32;
        let mut bytes_transferred = 0_usize;

        // Phase 1: Real-to-complex Z-pencils.
        let xy_ranges = partition_range(nx * ny, n_parts.clamp(1, nx * ny));
        let mut specs1 = Vec::with_capacity(xy_ranges.len());

        for (cid, &(xy0, xy1)) in xy_ranges.iter().enumerate() {
            let batch = xy1 - xy0;
            let slice = &input[(xy0 * nz)..(xy1 * nz)];
            let mut payload = encode_header(
                F::KIND_R2C,
                WireDir::Forward,
                self.cfg.use_auto_engine,
                nz,
                1,
                batch,
                slice.len() * F::WIRE_REAL_BYTES,
            )?;
            F::encode_real(slice, &mut payload);
            bytes_transferred += payload.len();
            specs1.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs1.len();
        let rep1 = self
            .transport
            .submit_job(&ClusterJob::new(self.cfg.job_seed, specs1), &cancel)?;
        retries += rep1.retries;

        if rep1.results.len() != xy_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "rfft3d phase 1 chunk count mismatch: expected {}, got {}",
                    xy_ranges.len(),
                    rep1.results.len()
                ),
            });
        }

        for (cid, (res, &(xy0, xy1))) in rep1.results.iter().zip(xy_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (xy1 - xy0) * nz_spec,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            F::decode_complex_into(raw, &mut spectrum[(xy0 * nz_spec)..(xy1 * nz_spec)]);
        }

        // Phase 2: Complex 2D XY-plane slabs across the half-spectrum Z axis (`0..nz_spec`).
        let z_ranges = partition_range(nz_spec, n_parts.clamp(1, nz_spec));
        let plane = nx * ny;
        let mut specs2 = Vec::with_capacity(z_ranges.len());

        for (cid, &(z0, z1)) in z_ranges.iter().enumerate() {
            let batch_z = z1 - z0;
            let mut payload = encode_header(
                F::KIND_2D,
                WireDir::Forward,
                self.cfg.use_auto_engine,
                nx,
                ny,
                batch_z,
                batch_z * plane * F::WIRE_COMPLEX_BYTES,
            )?;

            for z in z0..z1 {
                for x in 0..nx {
                    for y in 0..ny {
                        F::encode_one_complex(spectrum[(x * ny + y) * nz_spec + z], &mut payload);
                    }
                }
            }

            bytes_transferred += payload.len();
            specs2.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs2.len();
        let rep2 = self.transport.submit_job(
            &ClusterJob::new(self.cfg.job_seed.wrapping_add(1), specs2),
            &cancel,
        )?;
        retries += rep2.retries;

        if rep2.results.len() != z_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "rfft3d phase 2 chunk count mismatch: expected {}, got {}",
                    z_ranges.len(),
                    rep2.results.len()
                ),
            });
        }

        for (cid, (res, &(z0, z1))) in rep2.results.iter().zip(z_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (z1 - z0) * plane,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            let mut offset = 0_usize;

            for z in z0..z1 {
                for x in 0..nx {
                    for y in 0..ny {
                        spectrum[(x * ny + y) * nz_spec + z] = F::decode_complex_at(raw, offset);
                        offset += 1;
                    }
                }
            }
        }

        Ok(DistributedStats {
            phases: 2,
            total_chunks,
            retries,
            bytes_transferred,
            worker_count: self.transport.live_worker_count(),
        })
    }

    /// Execute a normalized (`1 / (nx * ny * nz)`) distributed 3D complex-to-real inverse FFT
    /// mapping Hermitian `[nx][ny][nz / 2 + 1]` `spectrum` back into real `[nx][ny][nz]` `output`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] on slice length mismatch or cluster execution error.
    pub fn inverse_normalized(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
    ) -> Result<DistributedStats, DistributedFftError> {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let nz_spec = self.spectrum_nz();
        let expected_in = nx * ny * nz_spec;
        let expected_out = nx * ny * nz;

        if spectrum.len() != expected_in {
            return Err(FftError::LengthMismatch {
                expected: expected_in,
                actual: spectrum.len(),
            }
            .into());
        }

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        let cancel = ClusterCancelToken::none();
        let n_parts = self.partition_count();
        let plane = nx * ny;
        let mut total_chunks = 0_usize;
        let mut retries = 0_u32;
        let mut bytes_transferred = 0_usize;
        let mut work = vec![Complex::new(F::ZERO, F::ZERO); expected_in];

        // Phase 1: Normalized inverse 2D XY-plane slabs across Z half-spectrum.
        let z_ranges = partition_range(nz_spec, n_parts.clamp(1, nz_spec));
        let mut specs1 = Vec::with_capacity(z_ranges.len());

        for (cid, &(z0, z1)) in z_ranges.iter().enumerate() {
            let batch_z = z1 - z0;
            let mut payload = encode_header(
                F::KIND_2D,
                WireDir::InverseNormalized,
                self.cfg.use_auto_engine,
                nx,
                ny,
                batch_z,
                batch_z * plane * F::WIRE_COMPLEX_BYTES,
            )?;

            for z in z0..z1 {
                for x in 0..nx {
                    for y in 0..ny {
                        F::encode_one_complex(spectrum[(x * ny + y) * nz_spec + z], &mut payload);
                    }
                }
            }

            bytes_transferred += payload.len();
            specs1.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs1.len();
        let rep1 = self
            .transport
            .submit_job(&ClusterJob::new(self.cfg.job_seed, specs1), &cancel)?;
        retries += rep1.retries;

        if rep1.results.len() != z_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "irfft3d phase 1 chunk count mismatch: expected {}, got {}",
                    z_ranges.len(),
                    rep1.results.len()
                ),
            });
        }

        for (cid, (res, &(z0, z1))) in rep1.results.iter().zip(z_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (z1 - z0) * plane,
                F::WIRE_COMPLEX_BYTES,
                "complex",
            )?;
            let mut offset = 0_usize;

            for z in z0..z1 {
                for x in 0..nx {
                    for y in 0..ny {
                        work[(x * ny + y) * nz_spec + z] = F::decode_complex_at(raw, offset);
                        offset += 1;
                    }
                }
            }
        }

        // Phase 2: Normalized complex-to-real Z-pencils.
        let xy_ranges = partition_range(plane, n_parts.clamp(1, plane));
        let mut specs2 = Vec::with_capacity(xy_ranges.len());

        for (cid, &(xy0, xy1)) in xy_ranges.iter().enumerate() {
            let batch = xy1 - xy0;
            let slice = &work[(xy0 * nz_spec)..(xy1 * nz_spec)];
            let mut payload = encode_header(
                F::KIND_C2R,
                WireDir::InverseNormalized,
                self.cfg.use_auto_engine,
                nz,
                1,
                batch,
                slice.len() * F::WIRE_COMPLEX_BYTES,
            )?;
            F::encode_complex(slice, &mut payload);
            bytes_transferred += payload.len();
            specs2.push(ChunkSpec::new(cid as u64, payload));
        }

        total_chunks += specs2.len();
        let rep2 = self.transport.submit_job(
            &ClusterJob::new(self.cfg.job_seed.wrapping_add(1), specs2),
            &cancel,
        )?;
        retries += rep2.retries;

        if rep2.results.len() != xy_ranges.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "irfft3d phase 2 chunk count mismatch: expected {}, got {}",
                    xy_ranges.len(),
                    rep2.results.len()
                ),
            });
        }

        for (cid, (res, &(xy0, xy1))) in rep2.results.iter().zip(xy_ranges.iter()).enumerate() {
            bytes_transferred += res.payload.len();
            let raw = validate_chunk_bytes(
                res.chunk_id,
                cid as u64,
                &res.payload,
                (xy1 - xy0) * nz,
                F::WIRE_REAL_BYTES,
                "real",
            )?;
            F::decode_real_into(raw, &mut output[(xy0 * nz)..(xy1 * nz)]);
        }

        Ok(DistributedStats {
            phases: 2,
            total_chunks,
            retries,
            bytes_transferred,
            worker_count: self.transport.live_worker_count(),
        })
    }

    fn partition_count(&self) -> usize {
        match self.cfg.decomposition {
            DistributedDecomposition::Slab { num_slabs } => num_slabs.max(1),
            DistributedDecomposition::Pencil { px, py } => px.saturating_mul(py).max(1),
        }
    }
}

fn partition_range(total: usize, parts: usize) -> Vec<(usize, usize)> {
    let p = parts.clamp(1, total);
    let base = total / p;
    let rem = total % p;
    let mut out = Vec::with_capacity(p);
    let mut start = 0_usize;

    for i in 0..p {
        let len = base + usize::from(i < rem);
        out.push((start, start + len));
        start += len;
    }

    out
}
