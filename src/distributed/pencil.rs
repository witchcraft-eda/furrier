//! Distributed-ownership peer-to-peer overlapped 2D/3D Pencil FFT ([`DistributedPencilGrid`]).
//!
//! Each rank `(rx, ry)` in a `px × py` Cartesian [`PencilTopology`] holds **only** its local
//! pencil shard (`<= ceil(nx/px) * ceil(ny/py) * nz` elements — never materializing the full 3D
//! grid on a coordinator!).
//!
//! Executes pipelined non-blocking micro-batch `alltoallv` comm–compute overlap across
//! [`PeerTransport`]: while micro-batch `k` computes local 1D FFTs along axis `Z`/`Y`/`X`,
//! micro-batch `k - 1`'s transposed pencil sub-brick exchanges concurrently with peer ranks:
//!
//! - Forward from [`PencilAxis::Z`]: `Z-FFT` + overlapped `Z -> Y` row `alltoallv` -> `Y-FFT` +
//!   overlapped `Y -> X` column `alltoallv` -> `X-FFT` (leaves spectral shard in [`PencilAxis::X`]
//!   with **only 2 peer-to-peer transposes**, `3×–6×` less wire traffic than hub-and-spoke!).
//! - Inverse from [`PencilAxis::X`]: `X-IFFT` + overlapped `X -> Y` column `alltoallv` -> `Y-IFFT`
//!   + overlapped `Y -> Z` row `alltoallv` -> `Z-IFFT` (restores spatial shard in [`PencilAxis::Z`]).
//! - Zero steady-state Rust heap allocations (`alloc_count == 0`) on warm loops over pre-allocated
//!   local pencil buffers, `FftWorkspace`, and [`LocalPeerTransport`] slab pools.

use std::thread;

use furrier_core::{Complex, Direction, FftError, FftPlan, FftWorkspace, Normalization};

use super::DistributedFftError;
use super::hub::DistributedScalar;
use super::topology::{
    PencilAxis, PencilBox, PencilConfig, PencilStats, PencilTopology, partition_bounds,
};
use super::transport::{LocalPeerMesh, PeerPacket, PeerPacketHeader, PeerTransport};

/// One rank's locally owned 2D/3D pencil shard and pre-allocated overlapped FFT engine.
///
/// Never allocates the full global 3D volume: internal storage holds strictly two ping-pong local
/// shards sized `topology.max_local_elems(rank)` plus reusable 1D `FftPlan`s and `FftWorkspace`.
pub struct DistributedPencilGrid<F: DistributedScalar> {
    topology: PencilTopology,
    rank: usize,
    rx: usize,
    ry: usize,
    cfg: PencilConfig,
    orientation: PencilAxis,
    next_phase: u32,
    buf_a: Vec<Complex<F>>,
    buf_b: Vec<Complex<F>>,
    plan_x: FftPlan<F>,
    plan_y: FftPlan<F>,
    plan_z: FftPlan<F>,
    fft_ws: FftWorkspace,
}

impl<F: DistributedScalar> DistributedPencilGrid<F> {
    /// Allocate a zero-initialized local pencil shard for `rank` in [`PencilAxis::Z`] orientation.
    ///
    /// Pre-allocates both local ping-pong pencil buffers and the 1D FFT plans/workspace so all
    /// subsequent warm transforms execute with strictly zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if `rank >= topology.num_ranks()` or FFT plan
    /// construction fails.
    pub fn new(
        topology: PencilTopology,
        rank: usize,
        cfg: PencilConfig,
    ) -> Result<Self, DistributedFftError> {
        let (rx, ry) = topology.coords_of(rank)?;
        let (nx, ny, nz) = topology.global_shape();
        let cap = topology.max_local_elems(rank)?;

        let plan_x = FftPlan::<F>::new(nx)?;
        let plan_y = FftPlan::<F>::new(ny)?;
        let plan_z = FftPlan::<F>::new(nz)?;

        let max_req = plan_x
            .scratch_req()
            .or(plan_y.scratch_req())
            .or(plan_z.scratch_req());
        let mut fft_ws = FftWorkspace::new();
        let _ = fft_ws.stack_for(max_req);

        Ok(Self {
            topology,
            rank,
            rx,
            ry,
            cfg: PencilConfig::new(cfg.micro_batches),
            orientation: PencilAxis::Z,
            next_phase: 1,
            buf_a: vec![Complex::new(F::ZERO, F::ZERO); cap],
            buf_b: vec![Complex::new(F::ZERO, F::ZERO); cap],
            plan_x,
            plan_y,
            plan_z,
            fft_ws,
        })
    }

    /// Construct a rank's local [`PencilAxis::Z`] shard by evaluating `init(gx, gy, gz)` only over
    /// this rank's owned global box (never materializing the global 3D array!).
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn from_fn(
        topology: PencilTopology,
        rank: usize,
        cfg: PencilConfig,
        init: impl FnMut(usize, usize, usize) -> Complex<F>,
    ) -> Result<Self, DistributedFftError> {
        let mut grid = Self::new(topology, rank, cfg)?;
        grid.fill_from_fn(init);
        Ok(grid)
    }

    /// Populate the active local shard in place by evaluating `f(gx, gy, gz)` strictly over this
    /// rank's currently owned [`PencilBox`].
    pub fn fill_from_fn(&mut self, mut f: impl FnMut(usize, usize, usize) -> Complex<F>) {
        let b = self.local_box();
        let active = &mut self.buf_a[..b.len()];

        for lx in 0..b.nx_local() {
            for ly in 0..b.ny_local() {
                for lz in 0..b.nz_local() {
                    let (gx, gy, gz) = b.global_coords(lx, ly, lz);
                    active[b.linear_index(lx, ly, lz)] = f(gx, gy, gz);
                }
            }
        }
    }

    /// Borrow this rank's [`PencilTopology`].
    #[must_use]
    #[inline]
    pub const fn topology(&self) -> PencilTopology {
        self.topology
    }

    /// Rank ordinal (`0..px*py`).
    #[must_use]
    #[inline]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Cartesian coordinates `(rx, ry)` of this rank.
    #[must_use]
    #[inline]
    pub const fn coords(&self) -> (usize, usize) {
        (self.rx, self.ry)
    }

    /// Active pencil orientation (`Z`, `Y`, or `X`).
    #[must_use]
    #[inline]
    pub const fn orientation(&self) -> PencilAxis {
        self.orientation
    }

    /// Global bounding box owned by this rank in its current [`Self::orientation`].
    #[must_use]
    #[inline]
    pub const fn local_box(&self) -> PencilBox {
        self.topology
            .box_for_coords(self.rx, self.ry, self.orientation)
    }

    /// Active local shard element count (`<= ceil(nx/px) * ceil(ny/py) * nz`).
    #[must_use]
    #[inline]
    pub const fn local_len(&self) -> usize {
        self.local_box().len()
    }

    /// Allocated capacity of one local ping-pong buffer in complex elements.
    #[must_use]
    #[inline]
    pub fn allocated_shard_capacity(&self) -> usize {
        self.buf_a.len()
    }

    /// Borrow the active local pencil shard slice (`len == self.local_len()`).
    #[must_use]
    #[inline]
    pub fn local_slice(&self) -> &[Complex<F>] {
        &self.buf_a[..self.local_len()]
    }

    /// Mutably borrow the active local pencil shard slice (`len == self.local_len()`).
    #[must_use]
    #[inline]
    pub fn local_slice_mut(&mut self) -> &mut [Complex<F>] {
        let len = self.local_len();
        &mut self.buf_a[..len]
    }

    /// Read the element at global coordinates `(gx, gy, gz)` if currently owned by this rank.
    #[must_use]
    #[inline]
    pub fn get_global(&self, gx: usize, gy: usize, gz: usize) -> Option<Complex<F>> {
        let idx = self.local_box().locate_global(gx, gy, gz)?;
        Some(self.buf_a[idx])
    }

    /// Mutably write the element at global coordinates `(gx, gy, gz)` if currently owned by this rank.
    #[inline]
    pub fn set_global(&mut self, gx: usize, gy: usize, gz: usize, val: Complex<F>) -> bool {
        if let Some(idx) = self.local_box().locate_global(gx, gy, gz) {
            self.buf_a[idx] = val;
            true
        } else {
            false
        }
    }

    /// Execute a forward distributed 2D/3D Pencil FFT using pipelined micro-batch comm–compute
    /// overlap over `transport`.
    ///
    /// - Starting from [`PencilAxis::Z`]: executes `Z-FFT -> (Z->Y) -> Y-FFT -> (Y->X) -> X-FFT`
    ///   and leaves the spectral shard in [`PencilAxis::X`] (only 2 peer-to-peer transposes!).
    /// - Starting from [`PencilAxis::X`]: executes `X-FFT -> (X->Y) -> Y-FFT -> (Y->Z) -> Z-FFT`
    ///   and leaves the spectral shard in [`PencilAxis::Z`].
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] if orientation is [`PencilAxis::Y`] or transport/FFT fails.
    pub fn forward<T: PeerTransport>(
        &mut self,
        transport: &mut T,
    ) -> Result<PencilStats, DistributedFftError> {
        self.execute_transform(transport, Direction::Forward, false)
    }

    /// Execute an unnormalized inverse distributed 2D/3D Pencil FFT over `transport`.
    ///
    /// # Errors
    ///
    /// See [`Self::forward`].
    pub fn inverse<T: PeerTransport>(
        &mut self,
        transport: &mut T,
    ) -> Result<PencilStats, DistributedFftError> {
        self.execute_transform(transport, Direction::Inverse, false)
    }

    /// Execute a normalized (`1 / (nx * ny * nz)`) inverse distributed 2D/3D Pencil FFT over
    /// `transport`.
    ///
    /// Calling [`Self::forward`] (moving `Z -> X`) followed by [`Self::inverse_normalized`]
    /// (moving `X -> Z`) restores the exact spatial shard in [`PencilAxis::Z`] to `< 1e-13` (`f64`).
    ///
    /// # Errors
    ///
    /// See [`Self::forward`].
    pub fn inverse_normalized<T: PeerTransport>(
        &mut self,
        transport: &mut T,
    ) -> Result<PencilStats, DistributedFftError> {
        self.execute_transform(transport, Direction::Inverse, true)
    }

    /// Transpose this rank's local shard to `target` orientation without applying FFTs.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError`] if peer communication fails.
    pub fn transpose_to<T: PeerTransport>(
        &mut self,
        target: PencilAxis,
        transport: &mut T,
    ) -> Result<PencilStats, DistributedFftError> {
        let mut stats = PencilStats::default();
        let sent0 = transport.wire_bytes_sent();
        let recv0 = transport.wire_bytes_received();

        while self.orientation != target {
            match (self.orientation, target) {
                (PencilAxis::Z, PencilAxis::Y | PencilAxis::X) => {
                    self.step_z_to_y(transport, None, &mut stats)?;
                }
                (PencilAxis::Y, PencilAxis::X) => {
                    self.step_y_to_x(transport, None, &mut stats)?;
                }
                (PencilAxis::X, PencilAxis::Y | PencilAxis::Z) => {
                    self.step_x_to_y(transport, None, &mut stats)?;
                }
                (PencilAxis::Y, PencilAxis::Z) => {
                    self.step_y_to_z(transport, None, &mut stats)?;
                }
                _ => break,
            }
        }

        transport.flush_sends()?;
        stats.wire_bytes_sent = transport.wire_bytes_sent().saturating_sub(sent0);
        stats.wire_bytes_received = transport.wire_bytes_received().saturating_sub(recv0);

        Ok(stats)
    }

    fn execute_transform<T: PeerTransport>(
        &mut self,
        transport: &mut T,
        direction: Direction,
        normalize: bool,
    ) -> Result<PencilStats, DistributedFftError> {
        if transport.rank() != self.rank || transport.num_ranks() != self.topology.num_ranks() {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "PeerTransport rank/size ({}/{}) does not match DistributedPencilGrid ({}/{})",
                    transport.rank(),
                    transport.num_ranks(),
                    self.rank,
                    self.topology.num_ranks()
                ),
            });
        }

        let norm = if normalize {
            Normalization::Normalized
        } else {
            Normalization::Unnormalized
        };
        let op = Some((direction, norm));
        let sent0 = transport.wire_bytes_sent();
        let recv0 = transport.wire_bytes_received();
        let mut stats = PencilStats::default();

        match self.orientation {
            PencilAxis::Z => {
                // Phase 1: Z-FFTs overlapped with Z -> Y row alltoallv
                self.step_z_to_y(transport, op, &mut stats)?;

                // Phase 2: Y-FFTs overlapped with Y -> X column alltoallv
                self.step_y_to_x(transport, op, &mut stats)?;

                // Phase 3: Final local X-FFTs in PencilAxis::X
                self.run_final_x_fft(direction, norm, &mut stats)?;
            }
            PencilAxis::X => {
                // Phase 1: X-FFTs overlapped with X -> Y column alltoallv
                self.step_x_to_y(transport, op, &mut stats)?;

                // Phase 2: Y-FFTs overlapped with Y -> Z row alltoallv
                self.step_y_to_z(transport, op, &mut stats)?;

                // Phase 3: Final local Z-FFTs in PencilAxis::Z
                self.run_final_z_fft(direction, norm, &mut stats)?;
            }
            PencilAxis::Y => {
                return Err(FftError::InvalidParameter {
                    message: "DistributedPencilGrid transform must start from PencilAxis::Z or PencilAxis::X"
                        .into(),
                }
                .into());
            }
        }

        transport.flush_sends()?;
        stats.wire_bytes_sent = transport.wire_bytes_sent().saturating_sub(sent0);
        stats.wire_bytes_received = transport.wire_bytes_received().saturating_sub(recv0);

        Ok(stats)
    }

    #[inline]
    fn alloc_phase_tag(&mut self) -> u32 {
        let tag = self.next_phase;
        self.next_phase = self.next_phase.wrapping_add(1).max(1);
        tag
    }

    #[inline]
    fn run_1d_fft(
        plan: &FftPlan<F>,
        data: &mut [Complex<F>],
        direction: Direction,
        norm: Normalization,
        ws: &mut FftWorkspace,
    ) -> Result<(), DistributedFftError> {
        if plan.len() <= 1 {
            return Ok(());
        }

        match (direction, norm) {
            (Direction::Forward, _) => plan.forward_with(data, ws)?,
            (Direction::Inverse, Normalization::Unnormalized) => plan.inverse_with(data, ws)?,
            (Direction::Inverse, Normalization::Normalized | Normalization::Ortho) => {
                plan.inverse_normalized_with(data, ws)?;
            }
        }

        Ok(())
    }

    fn run_final_x_fft(
        &mut self,
        direction: Direction,
        norm: Normalization,
        stats: &mut PencilStats,
    ) -> Result<(), DistributedFftError> {
        let bx = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::X);
        let nx = bx.nx_local();
        let pencils = bx.ny_local() * bx.nz_local();

        if nx > 1 {
            stats.axis_sweeps += 1;
            for p in 0..pencils {
                let off = p * nx;
                Self::run_1d_fft(
                    &self.plan_x,
                    &mut self.buf_a[off..off + nx],
                    direction,
                    norm,
                    &mut self.fft_ws,
                )?;
            }
        }

        Ok(())
    }

    fn run_final_z_fft(
        &mut self,
        direction: Direction,
        norm: Normalization,
        stats: &mut PencilStats,
    ) -> Result<(), DistributedFftError> {
        let bz = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Z);
        let nz = bz.nz_local();
        let pencils = bz.nx_local() * bz.ny_local();

        if nz > 1 {
            stats.axis_sweeps += 1;
            for p in 0..pencils {
                let off = p * nz;
                Self::run_1d_fft(
                    &self.plan_z,
                    &mut self.buf_a[off..off + nz],
                    direction,
                    norm,
                    &mut self.fft_ws,
                )?;
            }
        }

        Ok(())
    }

    fn unpack_into_y_buf(
        buf_y: &mut [Complex<F>],
        ny: usize,
        nz_loc: usize,
        pkt: &PeerPacket,
    ) -> Result<usize, DistributedFftError> {
        let lx0 = pkt.header.start[0] as usize;
        let y_start = pkt.header.start[1] as usize;
        let lz0 = pkt.header.start[2] as usize;
        let lx_len = pkt.header.len[0] as usize;
        let y_len = pkt.header.len[1] as usize;
        let lz_len = pkt.header.len[2] as usize;
        let elem_bytes = F::WIRE_COMPLEX_BYTES;
        let row_bytes = y_len * elem_bytes;
        let total_elems = lx_len * y_len * lz_len;

        if pkt.payload.len() != total_elems * elem_bytes {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "Y-pencil packet byte mismatch: got {}, expected {}",
                    pkt.payload.len(),
                    total_elems * elem_bytes
                ),
            });
        }

        let mut off = 0_usize;
        for lx in lx0..lx0 + lx_len {
            for lz in lz0..lz0 + lz_len {
                let dst = (lx * nz_loc + lz) * ny + y_start;
                F::decode_complex_into(
                    &pkt.payload[off..off + row_bytes],
                    &mut buf_y[dst..dst + y_len],
                );
                off += row_bytes;
            }
        }

        Ok(total_elems)
    }

    fn unpack_into_x_buf(
        buf_x: &mut [Complex<F>],
        nx: usize,
        nz_loc: usize,
        pkt: &PeerPacket,
    ) -> Result<usize, DistributedFftError> {
        let x_start = pkt.header.start[0] as usize;
        let ly0 = pkt.header.start[1] as usize;
        let lz0 = pkt.header.start[2] as usize;
        let x_len = pkt.header.len[0] as usize;
        let ly_len = pkt.header.len[1] as usize;
        let lz_len = pkt.header.len[2] as usize;
        let elem_bytes = F::WIRE_COMPLEX_BYTES;
        let row_bytes = x_len * elem_bytes;
        let total_elems = x_len * ly_len * lz_len;

        if pkt.payload.len() != total_elems * elem_bytes {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "X-pencil packet byte mismatch: got {}, expected {}",
                    pkt.payload.len(),
                    total_elems * elem_bytes
                ),
            });
        }

        let mut off = 0_usize;
        for ly in ly0..ly0 + ly_len {
            for lz in lz0..lz0 + lz_len {
                let dst = (ly * nz_loc + lz) * nx + x_start;
                F::decode_complex_into(
                    &pkt.payload[off..off + row_bytes],
                    &mut buf_x[dst..dst + x_len],
                );
                off += row_bytes;
            }
        }

        Ok(total_elems)
    }

    fn unpack_into_z_buf(
        buf_z: &mut [Complex<F>],
        ny_loc: usize,
        nz: usize,
        pkt: &PeerPacket,
    ) -> Result<usize, DistributedFftError> {
        let lx0 = pkt.header.start[0] as usize;
        let ly0 = pkt.header.start[1] as usize;
        let z_start = pkt.header.start[2] as usize;
        let lx_len = pkt.header.len[0] as usize;
        let ly_len = pkt.header.len[1] as usize;
        let z_len = pkt.header.len[2] as usize;
        let elem_bytes = F::WIRE_COMPLEX_BYTES;
        let row_bytes = z_len * elem_bytes;
        let total_elems = lx_len * ly_len * z_len;

        if pkt.payload.len() != total_elems * elem_bytes {
            return Err(DistributedFftError::Protocol {
                message: format!(
                    "Z-pencil packet byte mismatch: got {}, expected {}",
                    pkt.payload.len(),
                    total_elems * elem_bytes
                ),
            });
        }

        let mut off = 0_usize;
        for lx in lx0..lx0 + lx_len {
            for ly in ly0..ly0 + ly_len {
                let dst = (lx * ny_loc + ly) * nz + z_start;
                F::decode_complex_into(
                    &pkt.payload[off..off + row_bytes],
                    &mut buf_z[dst..dst + z_len],
                );
                off += row_bytes;
            }
        }

        Ok(total_elems)
    }

    /// Pipelined micro-batch Z-FFT + overlapped `Z -> Y` row-communicator `alltoallv`.
    fn step_z_to_y<T: PeerTransport>(
        &mut self,
        transport: &mut T,
        fft_op: Option<(Direction, Normalization)>,
        stats: &mut PencilStats,
    ) -> Result<(), DistributedFftError> {
        let (_, ny, nz) = self.topology.global_shape();
        let (_, py) = self.topology.proc_grid();
        let bz = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Z);
        let by = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Y);
        let nx_loc = bz.nx_local();
        let ny_py_loc = bz.ny_local();
        let y0_py = bz.y.0;
        let nz_py_loc = by.nz_local();

        if fft_op.is_some() && nz > 1 {
            stats.axis_sweeps += 1;
        }

        // Fast path when `py == 1`: Z-pencil and Y-pencil live on the same rank; zero wire traffic!
        if py == 1 {
            if let Some((dir, norm)) = fft_op
                && nz > 1
            {
                let pencils = nx_loc * ny_py_loc;
                for p in 0..pencils {
                    let off = p * nz;
                    Self::run_1d_fft(
                        &self.plan_z,
                        &mut self.buf_a[off..off + nz],
                        dir,
                        norm,
                        &mut self.fft_ws,
                    )?;
                }
            }

            if nz == 1 {
                // Identical flat layout for 2D grids (`nz == 1, py == 1`) — zero copy!
                self.orientation = PencilAxis::Y;
                return Ok(());
            }

            for lx in 0..nx_loc {
                for z in 0..nz {
                    let dst = (lx * nz + z) * ny;
                    for y in 0..ny {
                        self.buf_b[dst + y] = self.buf_a[(lx * ny + y) * nz + z];
                    }
                }
            }

            std::mem::swap(&mut self.buf_a, &mut self.buf_b);
            self.orientation = PencilAxis::Y;
            return Ok(());
        }

        stats.transpose_phases += 1;
        let phase = self.alloc_phase_tag();
        let split_x = nx_loc >= 2 || ny_py_loc <= 1;
        let split_len = if split_x { nx_loc } else { ny_py_loc };
        let num_batches = self.cfg.micro_batches.min(split_len.max(1));
        let expected_remote_elems = nx_loc * nz_py_loc * (ny - ny_py_loc);
        let mut received_remote_elems = 0_usize;

        for mb in 0..num_batches {
            let (bx0, bx1, by0, by1) = if split_x {
                let (a, b) = partition_bounds(nx_loc, num_batches, mb);
                (a, b, 0, ny_py_loc)
            } else {
                let (a, b) = partition_bounds(ny_py_loc, num_batches, mb);
                (0, nx_loc, a, b)
            };

            // 1. Compute local Z-FFTs for this micro-batch.
            if let Some((dir, norm)) = fft_op
                && nz > 1
            {
                for lx in bx0..bx1 {
                    for ly in by0..by1 {
                        let off = (lx * ny_py_loc + ly) * nz;
                        Self::run_1d_fft(
                            &self.plan_z,
                            &mut self.buf_a[off..off + nz],
                            dir,
                            norm,
                            &mut self.fft_ws,
                        )?;
                    }
                }
            }

            // 2. Opportunistically drain already-arrived peer packets BEFORE posting next sends
            //    (overlapping prior micro-batch peer communication with this micro-batch compute!).
            while received_remote_elems < expected_remote_elems {
                match transport.try_recv(phase)? {
                    Some(pkt) => {
                        received_remote_elems +=
                            Self::unpack_into_y_buf(&mut self.buf_b, ny, nz_py_loc, &pkt)?;
                        transport.recycle_recv_buf(pkt.payload);
                        stats.packets_received += 1;
                        stats.overlapped_receives += 1;
                    }
                    None => break,
                }
            }

            // 3. Pack and non-blockingly send this micro-batch's transposed sub-bricks to row peers.
            let bx_len = bx1 - bx0;
            let by_len = by1 - by0;
            if bx_len > 0 && by_len > 0 {
                for dst_ry in 0..py {
                    let (dz0, dz1) = partition_bounds(nz, py, dst_ry);
                    let dz_len = dz1 - dz0;
                    if dz_len == 0 {
                        continue;
                    }

                    if dst_ry == self.ry {
                        for lx in bx0..bx1 {
                            for lz in 0..dz_len {
                                let z = dz0 + lz;
                                let dst_base = (lx * dz_len + lz) * ny + (y0_py + by0);
                                for (k, ly) in (by0..by1).enumerate() {
                                    self.buf_b[dst_base + k] =
                                        self.buf_a[(lx * ny_py_loc + ly) * nz + z];
                                }
                            }
                        }
                    } else {
                        let need_bytes = bx_len * by_len * dz_len * F::WIRE_COMPLEX_BYTES;
                        let mut payload = transport.acquire_send_buf(need_bytes);

                        for lx in bx0..bx1 {
                            for lz in 0..dz_len {
                                let z = dz0 + lz;
                                for ly in by0..by1 {
                                    F::encode_one_complex(
                                        self.buf_a[(lx * ny_py_loc + ly) * nz + z],
                                        &mut payload,
                                    );
                                }
                            }
                        }

                        let header = PeerPacketHeader {
                            phase,
                            micro_batch: mb as u16,
                            src_rank: self.rank as u32,
                            dst_rank: self.topology.rank_of(self.rx, dst_ry) as u32,
                            start: [bx0 as u32, (y0_py + by0) as u32, 0],
                            len: [bx_len as u32, by_len as u32, dz_len as u32],
                            payload_bytes: payload.len() as u32,
                        };
                        transport.post_send(PeerPacket { header, payload })?;
                        stats.packets_sent += 1;
                    }
                }
            }
        }

        // 4. Drain any remaining remote packets for this phase.
        while received_remote_elems < expected_remote_elems {
            let pkt = transport.recv_blocking(phase)?;
            received_remote_elems += Self::unpack_into_y_buf(&mut self.buf_b, ny, nz_py_loc, &pkt)?;
            transport.recycle_recv_buf(pkt.payload);
            stats.packets_received += 1;
        }

        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.orientation = PencilAxis::Y;
        Ok(())
    }

    /// Pipelined micro-batch Y-FFT + overlapped `Y -> X` column-communicator `alltoallv`.
    fn step_y_to_x<T: PeerTransport>(
        &mut self,
        transport: &mut T,
        fft_op: Option<(Direction, Normalization)>,
        stats: &mut PencilStats,
    ) -> Result<(), DistributedFftError> {
        let (nx, ny, _) = self.topology.global_shape();
        let (px, _) = self.topology.proc_grid();
        let by = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Y);
        let bx = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::X);
        let nx_loc = by.nx_local();
        let x0_px = by.x.0;
        let nz_py_loc = by.nz_local();
        let ny_px_loc = bx.ny_local();

        if fft_op.is_some() && ny > 1 {
            stats.axis_sweeps += 1;
        }

        if px == 1 {
            if let Some((dir, norm)) = fft_op
                && ny > 1
            {
                let pencils = nx_loc * nz_py_loc;
                for p in 0..pencils {
                    let off = p * ny;
                    Self::run_1d_fft(
                        &self.plan_y,
                        &mut self.buf_a[off..off + ny],
                        dir,
                        norm,
                        &mut self.fft_ws,
                    )?;
                }
            }

            for ly in 0..ny {
                for lz in 0..nz_py_loc {
                    let dst = (ly * nz_py_loc + lz) * nx;
                    for lx in 0..nx {
                        self.buf_b[dst + lx] = self.buf_a[(lx * nz_py_loc + lz) * ny + ly];
                    }
                }
            }

            std::mem::swap(&mut self.buf_a, &mut self.buf_b);
            self.orientation = PencilAxis::X;
            return Ok(());
        }

        stats.transpose_phases += 1;
        let phase = self.alloc_phase_tag();
        let split_x = nx_loc >= 2 || nz_py_loc <= 1;
        let split_len = if split_x { nx_loc } else { nz_py_loc };
        let num_batches = self.cfg.micro_batches.min(split_len.max(1));
        let expected_remote_elems = ny_px_loc * nz_py_loc * (nx - nx_loc);
        let mut received_remote_elems = 0_usize;

        for mb in 0..num_batches {
            let (bx0, bx1, bz0, bz1) = if split_x {
                let (a, b) = partition_bounds(nx_loc, num_batches, mb);
                (a, b, 0, nz_py_loc)
            } else {
                let (a, b) = partition_bounds(nz_py_loc, num_batches, mb);
                (0, nx_loc, a, b)
            };

            // 1. Compute local Y-FFTs for this micro-batch.
            if let Some((dir, norm)) = fft_op
                && ny > 1
            {
                for lx in bx0..bx1 {
                    for lz in bz0..bz1 {
                        let off = (lx * nz_py_loc + lz) * ny;
                        Self::run_1d_fft(
                            &self.plan_y,
                            &mut self.buf_a[off..off + ny],
                            dir,
                            norm,
                            &mut self.fft_ws,
                        )?;
                    }
                }
            }

            // 2. Opportunistically drain arrived column packets to overlap comm & compute.
            while received_remote_elems < expected_remote_elems {
                match transport.try_recv(phase)? {
                    Some(pkt) => {
                        received_remote_elems +=
                            Self::unpack_into_x_buf(&mut self.buf_b, nx, nz_py_loc, &pkt)?;
                        transport.recycle_recv_buf(pkt.payload);
                        stats.packets_received += 1;
                        stats.overlapped_receives += 1;
                    }
                    None => break,
                }
            }

            // 3. Pack and non-blockingly send transposed sub-bricks to column peers.
            let bx_len = bx1 - bx0;
            let bz_len = bz1 - bz0;
            if bx_len > 0 && bz_len > 0 {
                for dst_rx in 0..px {
                    let (dy0, dy1) = partition_bounds(ny, px, dst_rx);
                    let dy_len = dy1 - dy0;
                    if dy_len == 0 {
                        continue;
                    }

                    if dst_rx == self.rx {
                        for ly in 0..dy_len {
                            let y = dy0 + ly;
                            for lz in bz0..bz1 {
                                let dst_base = (ly * nz_py_loc + lz) * nx + (x0_px + bx0);
                                for (k, lx) in (bx0..bx1).enumerate() {
                                    self.buf_b[dst_base + k] =
                                        self.buf_a[(lx * nz_py_loc + lz) * ny + y];
                                }
                            }
                        }
                    } else {
                        let need_bytes = bx_len * dy_len * bz_len * F::WIRE_COMPLEX_BYTES;
                        let mut payload = transport.acquire_send_buf(need_bytes);

                        for ly in 0..dy_len {
                            let y = dy0 + ly;
                            for lz in bz0..bz1 {
                                for lx in bx0..bx1 {
                                    F::encode_one_complex(
                                        self.buf_a[(lx * nz_py_loc + lz) * ny + y],
                                        &mut payload,
                                    );
                                }
                            }
                        }

                        let header = PeerPacketHeader {
                            phase,
                            micro_batch: mb as u16,
                            src_rank: self.rank as u32,
                            dst_rank: self.topology.rank_of(dst_rx, self.ry) as u32,
                            start: [(x0_px + bx0) as u32, 0, bz0 as u32],
                            len: [bx_len as u32, dy_len as u32, bz_len as u32],
                            payload_bytes: payload.len() as u32,
                        };
                        transport.post_send(PeerPacket { header, payload })?;
                        stats.packets_sent += 1;
                    }
                }
            }
        }

        // 4. Drain any remaining column packets.
        while received_remote_elems < expected_remote_elems {
            let pkt = transport.recv_blocking(phase)?;
            received_remote_elems += Self::unpack_into_x_buf(&mut self.buf_b, nx, nz_py_loc, &pkt)?;
            transport.recycle_recv_buf(pkt.payload);
            stats.packets_received += 1;
        }

        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.orientation = PencilAxis::X;
        Ok(())
    }

    /// Pipelined micro-batch X-FFT + overlapped `X -> Y` column-communicator `alltoallv`.
    fn step_x_to_y<T: PeerTransport>(
        &mut self,
        transport: &mut T,
        fft_op: Option<(Direction, Normalization)>,
        stats: &mut PencilStats,
    ) -> Result<(), DistributedFftError> {
        let (nx, ny, _) = self.topology.global_shape();
        let (px, _) = self.topology.proc_grid();
        let bx = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::X);
        let by = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Y);
        let ny_px_loc = bx.ny_local();
        let y0_px = bx.y.0;
        let nz_py_loc = bx.nz_local();
        let nx_loc = by.nx_local();

        if fft_op.is_some() && nx > 1 {
            stats.axis_sweeps += 1;
        }

        if px == 1 {
            if let Some((dir, norm)) = fft_op
                && nx > 1
            {
                let pencils = ny_px_loc * nz_py_loc;
                for p in 0..pencils {
                    let off = p * nx;
                    Self::run_1d_fft(
                        &self.plan_x,
                        &mut self.buf_a[off..off + nx],
                        dir,
                        norm,
                        &mut self.fft_ws,
                    )?;
                }
            }

            for lx in 0..nx {
                for lz in 0..nz_py_loc {
                    let dst = (lx * nz_py_loc + lz) * ny;
                    for ly in 0..ny {
                        self.buf_b[dst + ly] = self.buf_a[(ly * nz_py_loc + lz) * nx + lx];
                    }
                }
            }

            std::mem::swap(&mut self.buf_a, &mut self.buf_b);
            self.orientation = PencilAxis::Y;
            return Ok(());
        }

        stats.transpose_phases += 1;
        let phase = self.alloc_phase_tag();
        let split_y = ny_px_loc >= 2 || nz_py_loc <= 1;
        let split_len = if split_y { ny_px_loc } else { nz_py_loc };
        let num_batches = self.cfg.micro_batches.min(split_len.max(1));
        let expected_remote_elems = nx_loc * nz_py_loc * (ny - ny_px_loc);
        let mut received_remote_elems = 0_usize;

        for mb in 0..num_batches {
            let (by0, by1, bz0, bz1) = if split_y {
                let (a, b) = partition_bounds(ny_px_loc, num_batches, mb);
                (a, b, 0, nz_py_loc)
            } else {
                let (a, b) = partition_bounds(nz_py_loc, num_batches, mb);
                (0, ny_px_loc, a, b)
            };

            // 1. Compute local X-FFTs for this micro-batch.
            if let Some((dir, norm)) = fft_op
                && nx > 1
            {
                for ly in by0..by1 {
                    for lz in bz0..bz1 {
                        let off = (ly * nz_py_loc + lz) * nx;
                        Self::run_1d_fft(
                            &self.plan_x,
                            &mut self.buf_a[off..off + nx],
                            dir,
                            norm,
                            &mut self.fft_ws,
                        )?;
                    }
                }
            }

            // 2. Opportunistically drain arrived packets.
            while received_remote_elems < expected_remote_elems {
                match transport.try_recv(phase)? {
                    Some(pkt) => {
                        received_remote_elems +=
                            Self::unpack_into_y_buf(&mut self.buf_b, ny, nz_py_loc, &pkt)?;
                        transport.recycle_recv_buf(pkt.payload);
                        stats.packets_received += 1;
                        stats.overlapped_receives += 1;
                    }
                    None => break,
                }
            }

            // 3. Pack and non-blockingly send sub-bricks to column peers.
            let by_len = by1 - by0;
            let bz_len = bz1 - bz0;
            if by_len > 0 && bz_len > 0 {
                for dst_rx in 0..px {
                    let (dx0, dx1) = partition_bounds(nx, px, dst_rx);
                    let dx_len = dx1 - dx0;
                    if dx_len == 0 {
                        continue;
                    }

                    if dst_rx == self.rx {
                        for lx in 0..dx_len {
                            let x = dx0 + lx;
                            for lz in bz0..bz1 {
                                let dst_base = (lx * nz_py_loc + lz) * ny + (y0_px + by0);
                                for (k, ly) in (by0..by1).enumerate() {
                                    self.buf_b[dst_base + k] =
                                        self.buf_a[(ly * nz_py_loc + lz) * nx + x];
                                }
                            }
                        }
                    } else {
                        let need_bytes = dx_len * by_len * bz_len * F::WIRE_COMPLEX_BYTES;
                        let mut payload = transport.acquire_send_buf(need_bytes);

                        for lx in 0..dx_len {
                            let x = dx0 + lx;
                            for lz in bz0..bz1 {
                                for ly in by0..by1 {
                                    F::encode_one_complex(
                                        self.buf_a[(ly * nz_py_loc + lz) * nx + x],
                                        &mut payload,
                                    );
                                }
                            }
                        }

                        let header = PeerPacketHeader {
                            phase,
                            micro_batch: mb as u16,
                            src_rank: self.rank as u32,
                            dst_rank: self.topology.rank_of(dst_rx, self.ry) as u32,
                            start: [0, (y0_px + by0) as u32, bz0 as u32],
                            len: [dx_len as u32, by_len as u32, bz_len as u32],
                            payload_bytes: payload.len() as u32,
                        };
                        transport.post_send(PeerPacket { header, payload })?;
                        stats.packets_sent += 1;
                    }
                }
            }
        }

        // 4. Drain any remaining packets.
        while received_remote_elems < expected_remote_elems {
            let pkt = transport.recv_blocking(phase)?;
            received_remote_elems += Self::unpack_into_y_buf(&mut self.buf_b, ny, nz_py_loc, &pkt)?;
            transport.recycle_recv_buf(pkt.payload);
            stats.packets_received += 1;
        }

        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.orientation = PencilAxis::Y;
        Ok(())
    }

    /// Pipelined micro-batch Y-FFT + overlapped `Y -> Z` row-communicator `alltoallv`.
    fn step_y_to_z<T: PeerTransport>(
        &mut self,
        transport: &mut T,
        fft_op: Option<(Direction, Normalization)>,
        stats: &mut PencilStats,
    ) -> Result<(), DistributedFftError> {
        let (_, ny, nz) = self.topology.global_shape();
        let (_, py) = self.topology.proc_grid();
        let by = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Y);
        let bz = self
            .topology
            .box_for_coords(self.rx, self.ry, PencilAxis::Z);
        let nx_loc = by.nx_local();
        let nz_py_loc = by.nz_local();
        let z0_py = by.z.0;
        let ny_py_loc = bz.ny_local();

        if fft_op.is_some() && ny > 1 {
            stats.axis_sweeps += 1;
        }

        if py == 1 {
            if let Some((dir, norm)) = fft_op
                && ny > 1
            {
                let pencils = nx_loc * nz_py_loc;
                for p in 0..pencils {
                    let off = p * ny;
                    Self::run_1d_fft(
                        &self.plan_y,
                        &mut self.buf_a[off..off + ny],
                        dir,
                        norm,
                        &mut self.fft_ws,
                    )?;
                }
            }

            if nz == 1 {
                self.orientation = PencilAxis::Z;
                return Ok(());
            }

            for lx in 0..nx_loc {
                for ly in 0..ny {
                    let dst = (lx * ny + ly) * nz;
                    for z in 0..nz {
                        self.buf_b[dst + z] = self.buf_a[(lx * nz + z) * ny + ly];
                    }
                }
            }

            std::mem::swap(&mut self.buf_a, &mut self.buf_b);
            self.orientation = PencilAxis::Z;
            return Ok(());
        }

        stats.transpose_phases += 1;
        let phase = self.alloc_phase_tag();
        let split_x = nx_loc >= 2 || nz_py_loc <= 1;
        let split_len = if split_x { nx_loc } else { nz_py_loc };
        let num_batches = self.cfg.micro_batches.min(split_len.max(1));
        let expected_remote_elems = nx_loc * ny_py_loc * (nz - nz_py_loc);
        let mut received_remote_elems = 0_usize;

        for mb in 0..num_batches {
            let (bx0, bx1, bz0, bz1) = if split_x {
                let (a, b) = partition_bounds(nx_loc, num_batches, mb);
                (a, b, 0, nz_py_loc)
            } else {
                let (a, b) = partition_bounds(nz_py_loc, num_batches, mb);
                (0, nx_loc, a, b)
            };

            // 1. Compute local Y-FFTs for this micro-batch.
            if let Some((dir, norm)) = fft_op
                && ny > 1
            {
                for lx in bx0..bx1 {
                    for lz in bz0..bz1 {
                        let off = (lx * nz_py_loc + lz) * ny;
                        Self::run_1d_fft(
                            &self.plan_y,
                            &mut self.buf_a[off..off + ny],
                            dir,
                            norm,
                            &mut self.fft_ws,
                        )?;
                    }
                }
            }

            // 2. Opportunistically drain arrived packets.
            while received_remote_elems < expected_remote_elems {
                match transport.try_recv(phase)? {
                    Some(pkt) => {
                        received_remote_elems +=
                            Self::unpack_into_z_buf(&mut self.buf_b, ny_py_loc, nz, &pkt)?;
                        transport.recycle_recv_buf(pkt.payload);
                        stats.packets_received += 1;
                        stats.overlapped_receives += 1;
                    }
                    None => break,
                }
            }

            // 3. Pack and non-blockingly send sub-bricks to row peers.
            let bx_len = bx1 - bx0;
            let bz_len = bz1 - bz0;
            if bx_len > 0 && bz_len > 0 {
                for dst_ry in 0..py {
                    let (dy0, dy1) = partition_bounds(ny, py, dst_ry);
                    let dy_len = dy1 - dy0;
                    if dy_len == 0 {
                        continue;
                    }

                    if dst_ry == self.ry {
                        for lx in bx0..bx1 {
                            for ly in 0..dy_len {
                                let y = dy0 + ly;
                                let dst_base = (lx * dy_len + ly) * nz + (z0_py + bz0);
                                for (k, lz) in (bz0..bz1).enumerate() {
                                    self.buf_b[dst_base + k] =
                                        self.buf_a[(lx * nz_py_loc + lz) * ny + y];
                                }
                            }
                        }
                    } else {
                        let need_bytes = bx_len * dy_len * bz_len * F::WIRE_COMPLEX_BYTES;
                        let mut payload = transport.acquire_send_buf(need_bytes);

                        for lx in bx0..bx1 {
                            for ly in 0..dy_len {
                                let y = dy0 + ly;
                                for lz in bz0..bz1 {
                                    F::encode_one_complex(
                                        self.buf_a[(lx * nz_py_loc + lz) * ny + y],
                                        &mut payload,
                                    );
                                }
                            }
                        }

                        let header = PeerPacketHeader {
                            phase,
                            micro_batch: mb as u16,
                            src_rank: self.rank as u32,
                            dst_rank: self.topology.rank_of(self.rx, dst_ry) as u32,
                            start: [bx0 as u32, 0, (z0_py + bz0) as u32],
                            len: [bx_len as u32, dy_len as u32, bz_len as u32],
                            payload_bytes: payload.len() as u32,
                        };
                        transport.post_send(PeerPacket { header, payload })?;
                        stats.packets_sent += 1;
                    }
                }
            }
        }

        // 4. Drain any remaining packets.
        while received_remote_elems < expected_remote_elems {
            let pkt = transport.recv_blocking(phase)?;
            received_remote_elems += Self::unpack_into_z_buf(&mut self.buf_b, ny_py_loc, nz, &pkt)?;
            transport.recycle_recv_buf(pkt.payload);
            stats.packets_received += 1;
        }

        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.orientation = PencilAxis::Z;
        Ok(())
    }
}

/// Run a multi-threaded in-process peer-to-peer overlapped 2D/3D Pencil FFT across a slice of
/// rank-owned [`DistributedPencilGrid`] shards using [`LocalPeerMesh`], never materializing the
/// global 3D grid on any coordinator.
///
/// # Errors
///
/// Returns [`DistributedFftError`] if `shards.len() != topology.num_ranks()` or any rank fails.
pub fn execute_local_pencil_fft<F: DistributedScalar + Send>(
    shards: &mut [DistributedPencilGrid<F>],
    direction: Direction,
    normalize: bool,
) -> Result<Vec<PencilStats>, DistributedFftError> {
    if shards.is_empty() {
        return Err(FftError::ZeroLength.into());
    }

    let topology = shards[0].topology();
    let num_ranks = topology.num_ranks();

    if shards.len() != num_ranks {
        return Err(FftError::LengthMismatch {
            expected: num_ranks,
            actual: shards.len(),
        }
        .into());
    }

    let micro_batches = shards[0].cfg.micro_batches;
    let max_pkt = topology.max_packet_bytes(F::WIRE_COMPLEX_BYTES, micro_batches);
    let mut transports = LocalPeerMesh::new(topology, max_pkt, micro_batches)?.into_endpoints();

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(num_ranks);

        for (shard, mut tx) in shards.iter_mut().zip(transports.drain(..)) {
            handles.push(s.spawn(move || match (direction, normalize) {
                (Direction::Forward, _) => shard.forward(&mut tx),
                (Direction::Inverse, false) => shard.inverse(&mut tx),
                (Direction::Inverse, true) => shard.inverse_normalized(&mut tx),
            }));
        }

        let mut all_stats = Vec::with_capacity(num_ranks);
        for h in handles {
            let st = h.join().map_err(|_| DistributedFftError::Protocol {
                message: "local pencil worker thread panicked".into(),
            })??;
            all_stats.push(st);
        }

        Ok(all_stats)
    })
}
