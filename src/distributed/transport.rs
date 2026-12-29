//! Peer-to-peer packet framing (`PeerPacketHeader`, `PeerPacket`), transport abstraction
//! (`PeerTransport`), and zero-warm-allocation in-process shared-slab mesh transport
//! (`LocalPeerMesh`, `LocalPeerTransport`) for [`super::DistributedPencilGrid`].

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

use furrier_core::FftError;

use super::DistributedFftError;
use super::topology::PencilTopology;

/// Fixed 32-byte wire magic + metadata header describing one transposed pencil sub-brick packet.
pub const PEER_PACKET_MAGIC: [u8; 4] = *b"FP2P";

/// Serialized size of [`PeerPacketHeader`] in bytes.
pub const PEER_HEADER_BYTES: usize = 44;

/// Metadata accompanying a peer-to-peer pencil transpose micro-batch packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerPacketHeader {
    /// Monotonic transpose phase tag separating concurrent/pipelined phases cleanly.
    pub phase: u32,
    /// Micro-batch index within `phase`.
    pub micro_batch: u16,
    /// Source rank ordinal (`0..px*py`).
    pub src_rank: u32,
    /// Destination rank ordinal (`0..px*py`).
    pub dst_rank: u32,
    /// Destination-local sub-brick start indices `[lx0, ly0, lz0]`.
    pub start: [u32; 3],
    /// Destination-local sub-brick extents `[nx, ny, nz]`.
    pub len: [u32; 3],
    /// Byte length of the packed complex payload following this header.
    pub payload_bytes: u32,
}

impl PeerPacketHeader {
    /// Serialize this header into a fixed 44-byte little-endian array.
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; PEER_HEADER_BYTES] {
        let mut out = [0u8; PEER_HEADER_BYTES];
        out[0..4].copy_from_slice(&PEER_PACKET_MAGIC);
        out[4..8].copy_from_slice(&self.phase.to_le_bytes());
        out[8..10].copy_from_slice(&self.micro_batch.to_le_bytes());
        out[12..16].copy_from_slice(&self.src_rank.to_le_bytes());
        out[16..20].copy_from_slice(&self.dst_rank.to_le_bytes());
        out[20..24].copy_from_slice(&self.start[0].to_le_bytes());
        out[24..28].copy_from_slice(&self.start[1].to_le_bytes());
        out[28..32].copy_from_slice(&self.start[2].to_le_bytes());
        out[32..36].copy_from_slice(&self.len[0].to_le_bytes());
        out[36..40].copy_from_slice(&self.len[1].to_le_bytes());
        out[40..44].copy_from_slice(&self.len[2].to_le_bytes());
        out
    }

    /// Deserialize a [`PeerPacketHeader`] from a wire slice (`len >= PEER_HEADER_BYTES`).
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Protocol`] if the buffer is too short or magic mismatches.
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, DistributedFftError> {
        if bytes.len() < PEER_HEADER_BYTES {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "FP2P packet too short: {} < {PEER_HEADER_BYTES}",
                    bytes.len()
                ),
            });
        }

        if bytes[0..4] != PEER_PACKET_MAGIC {
            return Err(DistributedFftError::Protocol {
                message: "FP2P packet magic mismatch".into(),
            });
        }

        let phase = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        let micro_batch = u16::from_le_bytes([bytes[8], bytes[9]]);
        let src_rank = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let dst_rank = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let start = [
            u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
            u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]),
        ];
        let len = [
            u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]),
            u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]),
            u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]),
        ];
        let payload_bytes = u32::try_from(bytes.len() - PEER_HEADER_BYTES).map_err(|_| {
            DistributedFftError::Protocol {
                message: "FP2P packet payload exceeds u32".into(),
            }
        })?;

        Ok(Self {
            phase,
            micro_batch,
            src_rank,
            dst_rank,
            start,
            len,
            payload_bytes,
        })
    }

    /// Number of complex elements carried by this sub-brick packet.
    #[must_use]
    #[inline]
    pub const fn elem_count(self) -> usize {
        (self.len[0] as usize) * (self.len[1] as usize) * (self.len[2] as usize)
    }
}

/// Self-contained peer-to-peer pencil transpose packet carrying a reusable byte slab.
#[derive(Debug)]
pub struct PeerPacket {
    /// Sub-brick routing & destination coordinate metadata.
    pub header: PeerPacketHeader,
    /// Packed little-endian complex elements belonging to the sub-brick.
    pub payload: Vec<u8>,
}

/// Non-blocking peer-to-peer packet transport backing [`super::DistributedPencilGrid`].
///
/// Implementations provide non-blocking `post_send` and `try_recv` so micro-batch `k - 1`'s
/// transposed pencil sub-bricks exchange concurrently while micro-batch `k` executes local 1D FFTs.
/// Pooling send/receive buffers via [`Self::acquire_send_buf`] and [`Self::recycle_recv_buf`]
/// enables strictly zero steady-state heap allocations on warm loops.
pub trait PeerTransport {
    /// Local rank ordinal (`0..num_ranks()`).
    fn rank(&self) -> usize;

    /// Total number of ranks participating in the peer group.
    fn num_ranks(&self) -> usize;

    /// Acquire a cleared, reusable send buffer with capacity `>= min_bytes`.
    fn acquire_send_buf(&mut self, min_bytes: usize) -> Vec<u8>;

    /// Return a consumed receive payload buffer back to the transport's reusable slab pool.
    fn recycle_recv_buf(&mut self, buf: Vec<u8>);

    /// Enqueue `packet` for asynchronous non-blocking peer-to-peer delivery to
    /// `packet.header.dst_rank`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] if `dst_rank` is invalid or the transport failed.
    fn post_send(&mut self, packet: PeerPacket) -> Result<(), DistributedFftError>;

    /// Non-blocking poll for any arrived packet matching `phase`.
    ///
    /// Returns `Ok(None)` immediately if no packet for `phase` is ready.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] if the underlying peer transport failed.
    fn try_recv(&mut self, phase: u32) -> Result<Option<PeerPacket>, DistributedFftError>;

    /// Block until an incoming packet matching `phase` arrives.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] if the underlying peer transport disconnected or failed.
    fn recv_blocking(&mut self, phase: u32) -> Result<PeerPacket, DistributedFftError>;

    /// Wait for any pending background outbound sends posted by this rank to finish draining.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] if an asynchronous peer send failed.
    fn flush_sends(&mut self) -> Result<(), DistributedFftError> {
        Ok(())
    }

    /// Cumulative off-rank payload bytes sent by this rank.
    fn wire_bytes_sent(&self) -> u64;

    /// Cumulative off-rank payload bytes received by this rank.
    fn wire_bytes_received(&self) -> u64;
}

// ============================================================================
// In-Process Zero-Alloc Shared-Slab Multi-Worker Peer Transport
// ============================================================================

struct RankMailbox {
    queue: Mutex<VecDeque<PeerPacket>>,
    ready: Condvar,
}

impl RankMailbox {
    fn with_capacity(cap: usize) -> Self {
        let queue = Mutex::new(VecDeque::with_capacity(cap));
        let ready = Condvar::new();

        // Eagerly initialize the underlying OS condvar storage at mesh setup time so the first
        // blocking wait during a warm zero-allocation loop never triggers lazy heap allocation.
        if let Ok(guard) = queue.lock() {
            let _ = ready.wait_timeout(guard, std::time::Duration::ZERO);
        }

        Self { queue, ready }
    }
}

struct SharedLocalMesh {
    mailboxes: Vec<RankMailbox>,
    slab_pool: Mutex<Vec<Vec<u8>>>,
}

/// Factory creating a set of connected in-process [`LocalPeerTransport`] endpoints backed by
/// pre-allocated shared byte slabs and per-rank `Condvar` mailboxes.
///
/// Designed for deterministic testing, multi-threaded single-node pencil execution, and strictly
/// zero warm-loop heap allocations (`alloc_count == 0`).
pub struct LocalPeerMesh {
    endpoints: Vec<LocalPeerTransport>,
}

impl LocalPeerMesh {
    /// Construct an in-process peer mesh for `topology` with pre-allocated reusable slabs sized
    /// for `max_packet_bytes` and `micro_batches` pipelined slices per phase.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if `topology.num_ranks() == 0`.
    pub fn new(
        topology: PencilTopology,
        max_packet_bytes: usize,
        micro_batches: usize,
    ) -> Result<Self, DistributedFftError> {
        let num_ranks = topology.num_ranks();
        if num_ranks == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let mb = micro_batches.max(1);
        let (px, py) = topology.proc_grid();
        let max_peers = px.max(py);
        let inbox_cap = (max_peers * mb * 4).max(64);
        let total_slabs = (num_ranks * max_peers * mb * 2).max(num_ranks * 8);
        let slab_cap = max_packet_bytes.max(64);

        let mut mailboxes = Vec::with_capacity(num_ranks);
        for _ in 0..num_ranks {
            mailboxes.push(RankMailbox::with_capacity(inbox_cap));
        }

        let mut slabs = Vec::with_capacity(total_slabs);
        for _ in 0..total_slabs {
            slabs.push(Vec::with_capacity(slab_cap));
        }

        let shared = Arc::new(SharedLocalMesh {
            mailboxes,
            slab_pool: Mutex::new(slabs),
        });

        let mut endpoints = Vec::with_capacity(num_ranks);
        for rank in 0..num_ranks {
            endpoints.push(LocalPeerTransport {
                rank,
                shared: Arc::clone(&shared),
                bytes_sent: 0,
                bytes_received: 0,
            });
        }

        Ok(Self { endpoints })
    }

    /// Consume the mesh factory and return all `px * py` rank endpoints in rank order `0..num_ranks`.
    #[must_use]
    pub fn into_endpoints(self) -> Vec<LocalPeerTransport> {
        self.endpoints
    }
}

/// Per-rank in-process peer-to-peer transport endpoint backed by [`LocalPeerMesh`] shared slabs.
pub struct LocalPeerTransport {
    rank: usize,
    shared: Arc<SharedLocalMesh>,
    bytes_sent: u64,
    bytes_received: u64,
}

impl LocalPeerTransport {
    fn pop_matching_phase(queue: &mut VecDeque<PeerPacket>, phase: u32) -> Option<PeerPacket> {
        if let Some(front) = queue.front()
            && front.header.phase == phase
        {
            return queue.pop_front();
        }

        let pos = queue.iter().position(|p| p.header.phase == phase)?;
        queue.remove(pos)
    }
}

impl PeerTransport for LocalPeerTransport {
    #[inline]
    fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    fn num_ranks(&self) -> usize {
        self.shared.mailboxes.len()
    }

    fn acquire_send_buf(&mut self, min_bytes: usize) -> Vec<u8> {
        let mut buf = if let Ok(mut pool) = self.shared.slab_pool.lock() {
            pool.pop().unwrap_or_else(|| Vec::with_capacity(min_bytes))
        } else {
            Vec::with_capacity(min_bytes)
        };

        buf.clear();
        if buf.capacity() < min_bytes {
            buf.reserve(min_bytes - buf.capacity());
        }

        buf
    }

    fn recycle_recv_buf(&mut self, mut buf: Vec<u8>) {
        buf.clear();

        if let Ok(mut pool) = self.shared.slab_pool.lock()
            && pool.len() < pool.capacity()
        {
            pool.push(buf);
        }
    }

    fn post_send(&mut self, packet: PeerPacket) -> Result<(), DistributedFftError> {
        let dst = packet.header.dst_rank as usize;
        if dst >= self.shared.mailboxes.len() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "LocalPeerTransport invalid dst_rank {dst} (num_ranks={})",
                    self.shared.mailboxes.len()
                ),
            });
        }

        self.bytes_sent += packet.payload.len() as u64;

        let mb = &self.shared.mailboxes[dst];
        let mut q = mb
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        q.push_back(packet);
        mb.ready.notify_one();

        Ok(())
    }

    fn try_recv(&mut self, phase: u32) -> Result<Option<PeerPacket>, DistributedFftError> {
        let mb = &self.shared.mailboxes[self.rank];
        let mut q = mb
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(pkt) = Self::pop_matching_phase(&mut q, phase) {
            self.bytes_received += pkt.payload.len() as u64;
            return Ok(Some(pkt));
        }

        Ok(None)
    }

    fn recv_blocking(&mut self, phase: u32) -> Result<PeerPacket, DistributedFftError> {
        let mb = &self.shared.mailboxes[self.rank];
        let mut q = mb
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        loop {
            if let Some(pkt) = Self::pop_matching_phase(&mut q, phase) {
                self.bytes_received += pkt.payload.len() as u64;
                return Ok(pkt);
            }

            q = mb
                .ready
                .wait(q)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    #[inline]
    fn wire_bytes_sent(&self) -> u64 {
        self.bytes_sent
    }

    #[inline]
    fn wire_bytes_received(&self) -> u64 {
        self.bytes_received
    }
}
