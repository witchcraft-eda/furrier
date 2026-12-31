//! Peer-to-peer `cauldrun-cluster` transport adapter (`ClusterPeerEndpoint` &
//! `ClusterPeerTransport`, gated behind `feature = "cluster"`).
//!
//! Each rank binds its own lightweight `cauldrun_cluster::ClusterWorker` inbox listener and
//! connects directly to its peer ranks via dedicated `ClusterClient` links — zero central
//! coordinator ever materializes the full 3D grid or relays traffic!
//!
//! Outbound [`PeerTransport::post_send`] hands packets to a dedicated background sender thread
//! so TCP transmission genuinely overlaps with local micro-batch 1D FFT computation.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use cauldrun_cluster::{
    BlobStore, ChunkSpec, ClusterCancelToken, ClusterClient, ClusterJob, ClusterWorker,
    PeerHardwareSummary, WorkerCapabilities,
};

use super::DistributedFftError;
use super::transport::{PEER_HEADER_BYTES, PeerPacket, PeerPacketHeader, PeerTransport};

struct InboxState {
    queue: Mutex<VecDeque<PeerPacket>>,
    ready: Condvar,
}

impl InboxState {
    fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::with_capacity(64)),
            ready: Condvar::new(),
        }
    }
}

/// Bound `cauldrun-cluster` peer listener representing one rank's direct P2P receive endpoint.
///
/// Bind one [`ClusterPeerEndpoint`] per rank (for example on `127.0.0.1:0` or LAN addresses),
/// exchange `local_addr()` across ranks, then call [`Self::connect_peers`] on every rank to obtain
/// its [`ClusterPeerTransport`].
pub struct ClusterPeerEndpoint {
    rank: usize,
    worker: ClusterWorker,
    inbox: Arc<InboxState>,
}

impl ClusterPeerEndpoint {
    /// Bind a peer-to-peer pencil FFT receiver endpoint for `rank` on `addr`, advertising the
    /// local host's calibrated [`PeerHardwareSummary`].
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Cluster`] if TCP socket binding fails.
    pub fn bind(
        rank: usize,
        addr: SocketAddr,
        hostname: impl Into<String>,
    ) -> Result<Self, DistributedFftError> {
        Self::bind_with_hardware_summary(
            rank,
            addr,
            hostname,
            super::hub::local_peer_hardware_summary(),
        )
    }

    /// Bind a peer-to-peer pencil FFT receiver endpoint for `rank` on `addr` advertising an
    /// explicit [`PeerHardwareSummary`].
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Cluster`] if TCP socket binding fails.
    pub fn bind_with_hardware_summary(
        rank: usize,
        addr: SocketAddr,
        hostname: impl Into<String>,
        summary: PeerHardwareSummary,
    ) -> Result<Self, DistributedFftError> {
        let caps = WorkerCapabilities::detect_local(hostname).with_hardware_summary(&summary);
        let blobs = Arc::new(BlobStore::in_memory());
        let inbox = Arc::new(InboxState::new());
        let inbox_cb = Arc::clone(&inbox);

        let worker = ClusterWorker::bind(addr, caps, blobs, move |_ctx, raw| {
            let header = PeerPacketHeader::from_le_bytes(raw).map_err(|e| e.to_string())?;
            let payload = raw[PEER_HEADER_BYTES..].to_vec();
            let pkt = PeerPacket { header, payload };

            let mut q = inbox_cb
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.push_back(pkt);
            inbox_cb.ready.notify_one();

            Ok(Vec::new())
        })?;

        Ok(Self {
            rank,
            worker,
            inbox,
        })
    }

    /// Rank ordinal assigned to this endpoint.
    #[must_use]
    #[inline]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Socket address this peer endpoint is listening on.
    #[must_use]
    #[inline]
    pub fn local_addr(&self) -> SocketAddr {
        self.worker.local_addr()
    }

    /// Connect directly to all peer ranks in `peer_addrs` (indexed by rank `0..num_ranks`) and
    /// return a live non-blocking [`ClusterPeerTransport`].
    ///
    /// No connection is opened to `peer_addrs[self.rank]` (self-copies remain local in RAM).
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Protocol`] if `self.rank >= peer_addrs.len()`, or
    /// [`DistributedFftError::Cluster`] if connecting to any peer fails.
    pub fn connect_peers(
        self,
        peer_addrs: &[SocketAddr],
    ) -> Result<ClusterPeerTransport, DistributedFftError> {
        let num_ranks = peer_addrs.len();
        if self.rank >= num_ranks {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "ClusterPeerEndpoint rank {} out of bounds for {} peers",
                    self.rank, num_ranks
                ),
            });
        }

        let mut peer_clients: Vec<Option<ClusterClient>> = Vec::with_capacity(num_ranks);
        for (dst, &addr) in peer_addrs.iter().enumerate() {
            if dst == self.rank {
                peer_clients.push(None);
            } else {
                peer_clients.push(Some(ClusterClient::connect(&[addr])?));
            }
        }

        let send_queue = Arc::new(SendQueueState {
            inner: Mutex::new(SendQueueInner {
                pending: VecDeque::with_capacity(64),
                in_flight: 0,
                closed: false,
                last_err: None,
            }),
            has_work: Condvar::new(),
            drained: Condvar::new(),
        });

        let sq_bg = Arc::clone(&send_queue);
        let next_job_seed = Arc::new(AtomicU64::new(0xF270_0000 ^ ((self.rank as u64) << 32)));
        let seed_bg = Arc::clone(&next_job_seed);

        let sender_thread = thread::Builder::new()
            .name(format!("furrier-p2p-tx-{}", self.rank))
            .spawn(move || {
                let cancel = ClusterCancelToken::none();

                loop {
                    let pkt = {
                        let mut g = sq_bg
                            .inner
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);

                        while g.pending.is_empty() && !g.closed {
                            g = sq_bg
                                .has_work
                                .wait(g)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }

                        match g.pending.pop_front() {
                            Some(p) => p,
                            None => break,
                        }
                    };

                    let dst = pkt.header.dst_rank as usize;
                    let res = match peer_clients.get(dst).and_then(Option::as_ref) {
                        Some(client) => {
                            let mut wire =
                                Vec::with_capacity(PEER_HEADER_BYTES + pkt.payload.len());
                            wire.extend_from_slice(&pkt.header.to_le_bytes());
                            wire.extend_from_slice(&pkt.payload);

                            let seed = seed_bg.fetch_add(1, Ordering::Relaxed);
                            let job = ClusterJob::new(seed, vec![ChunkSpec::new(0, wire)]);
                            client
                                .submit_job(&job, &cancel)
                                .map(|_| ())
                                .map_err(DistributedFftError::from)
                        }
                        None => Err(DistributedFftError::Protocol {
                            message: format!("no peer client for dst_rank {dst}"),
                        }),
                    };

                    let mut g = sq_bg
                        .inner
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.in_flight = g.in_flight.saturating_sub(1);

                    if let Err(err) = res
                        && g.last_err.is_none()
                    {
                        g.last_err = Some(err);
                    }

                    if g.in_flight == 0 && g.pending.is_empty() {
                        sq_bg.drained.notify_all();
                    }
                }
            })
            .map_err(|e| DistributedFftError::Protocol {
                message: format!("failed to spawn peer sender thread: {e}"),
            })?;

        Ok(ClusterPeerTransport {
            rank: self.rank,
            num_ranks,
            worker: Some(self.worker),
            inbox: self.inbox,
            send_queue,
            sender_thread: Some(sender_thread),
            slab_pool: Vec::with_capacity(32),
            bytes_sent: 0,
            bytes_received: 0,
        })
    }
}

struct SendQueueInner {
    pending: VecDeque<PeerPacket>,
    in_flight: usize,
    closed: bool,
    last_err: Option<DistributedFftError>,
}

struct SendQueueState {
    inner: Mutex<SendQueueInner>,
    has_work: Condvar,
    drained: Condvar,
}

/// Live `cauldrun-cluster` peer-to-peer [`PeerTransport`] with asynchronous background TCP send
/// overlap and direct peer-to-peer delivery (zero coordinator hub).
pub struct ClusterPeerTransport {
    rank: usize,
    num_ranks: usize,
    worker: Option<ClusterWorker>,
    inbox: Arc<InboxState>,
    send_queue: Arc<SendQueueState>,
    sender_thread: Option<JoinHandle<()>>,
    slab_pool: Vec<Vec<u8>>,
    bytes_sent: u64,
    bytes_received: u64,
}

impl ClusterPeerTransport {
    fn pop_matching_phase(queue: &mut VecDeque<PeerPacket>, phase: u32) -> Option<PeerPacket> {
        if let Some(front) = queue.front()
            && front.header.phase == phase
        {
            return queue.pop_front();
        }

        let pos = queue.iter().position(|p| p.header.phase == phase)?;
        queue.remove(pos)
    }

    /// Gracefully flush outbound sends, join the sender thread, and shut down this rank's peer
    /// listener.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        {
            let mut g = self
                .send_queue
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            g.closed = true;
            self.send_queue.has_work.notify_all();
        }

        if let Some(handle) = self.sender_thread.take() {
            let _ = handle.join();
        }

        if let Some(worker) = self.worker.take() {
            worker.shutdown();
        }
    }
}

impl Drop for ClusterPeerTransport {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

impl PeerTransport for ClusterPeerTransport {
    #[inline]
    fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    fn num_ranks(&self) -> usize {
        self.num_ranks
    }

    fn acquire_send_buf(&mut self, min_bytes: usize) -> Vec<u8> {
        let mut buf = self
            .slab_pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(min_bytes));
        buf.clear();
        if buf.capacity() < min_bytes {
            buf.reserve(min_bytes - buf.capacity());
        }
        buf
    }

    fn recycle_recv_buf(&mut self, mut buf: Vec<u8>) {
        buf.clear();
        if self.slab_pool.len() < 64 {
            self.slab_pool.push(buf);
        }
    }

    fn post_send(&mut self, packet: PeerPacket) -> Result<(), DistributedFftError> {
        let dst = packet.header.dst_rank as usize;
        if dst >= self.num_ranks || dst == self.rank {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "ClusterPeerTransport invalid peer dst_rank {dst} from rank {}",
                    self.rank
                ),
            });
        }

        self.bytes_sent += packet.payload.len() as u64;

        let mut g = self
            .send_queue
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        if let Some(err) = g.last_err.take() {
            return Err(err);
        }

        g.in_flight += 1;
        g.pending.push_back(packet);
        self.send_queue.has_work.notify_one();

        Ok(())
    }

    fn try_recv(&mut self, phase: u32) -> Result<Option<PeerPacket>, DistributedFftError> {
        let mut q = self
            .inbox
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
        let mut q = self
            .inbox
            .queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        loop {
            if let Some(pkt) = Self::pop_matching_phase(&mut q, phase) {
                self.bytes_received += pkt.payload.len() as u64;
                return Ok(pkt);
            }

            q = self
                .inbox
                .ready
                .wait(q)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    fn flush_sends(&mut self) -> Result<(), DistributedFftError> {
        let mut g = self
            .send_queue
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        while g.in_flight > 0 || !g.pending.is_empty() {
            g = self
                .send_queue
                .drained
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }

        if let Some(err) = g.last_err.take() {
            return Err(err);
        }

        Ok(())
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
