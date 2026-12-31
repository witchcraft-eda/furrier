//! Distributed 2D/3D FFT & RFFT module (`#![forbid(unsafe_code)]`, `std`).
//!
//! Provides two complementary distributed execution architectures:
//!
//! 1. **Peer-to-Peer Distributed-Ownership Overlapped 2D/3D Pencil FFT ([`DistributedPencilGrid`]):**
//!    Each `(px, py)` rank holds **only** its local 3D pencil shard (never materializing the full
//!    3D grid on a coordinator!) and exchanges transposed micro-batch pencil sub-bricks directly
//!    with row/column peers over [`PeerTransport`] (`LocalPeerTransport` for zero-alloc
//!    in-process multi-threaded execution and [`ClusterPeerTransport`] behind `feature = "cluster"`
//!    for live `cauldrun-cluster` peer-to-peer TCP), overlapping micro-batch `k` 1D FFT compute
//!    with micro-batch `k - 1` `alltoallv` peer transfers (`3×–6×` less wire traffic than
//!    hub-and-spoke!).
//!
//! 2. **Coordinator-Mediated Multi-Node 3D Slab & Pencil FFT/RFFT ([`DistributedFftPlan3D`],
//!    [`DistributedRfftPlan3D`], [`DistributedFftWorker`]):**
//!    Drop-in cluster-accelerated 3D FFT/RFFT over `cauldrun-cluster` workers for callers holding
//!    a host-resident 3D buffer.

#[cfg(feature = "cluster")]
mod cluster_peer;
mod hub;
mod pencil;
mod topology;
mod transport;

pub use cauldrun_cluster::{
    ArtifactPolicy, ClusterRoutingOptions, NodeTlsIdentity, PeerHardwareSummary,
    PoliteWorkstationConfig, PullCoordinator, PullWorker, WorkloadAffinity,
};
#[cfg(feature = "cluster")]
pub use cluster_peer::{ClusterPeerEndpoint, ClusterPeerTransport};
pub use hub::{
    DistributedDecomposition, DistributedFftConfig, DistributedFftError, DistributedFftPlan3D,
    DistributedFftWorker, DistributedRfftPlan3D, DistributedScalar, DistributedStats,
    local_peer_hardware_summary,
};
pub use pencil::{DistributedPencilGrid, execute_local_pencil_fft};
pub use topology::{PencilAxis, PencilBox, PencilConfig, PencilStats, PencilTopology};
pub use transport::{
    LocalPeerMesh, LocalPeerTransport, PEER_HEADER_BYTES, PEER_PACKET_MAGIC, PeerPacket,
    PeerPacketHeader, PeerTransport,
};
