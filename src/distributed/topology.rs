//! 2D Cartesian pencil decomposition topology (`PencilTopology`), axis orientations
//! (`PencilAxis`), local 3D shard boxes (`PencilBox`), configuration (`PencilConfig`), and
//! telemetry (`PencilStats`) for distributed-ownership 2D/3D Pencil FFTs.

use furrier_core::FftError;

use super::DistributedFftError;

/// Compute the `[start, end)` half-open interval assigned to partition `idx` out of `parts`
/// balanced partitions of `len` elements in O(1) with zero heap allocations.
#[must_use]
#[inline]
pub(crate) const fn partition_bounds(len: usize, parts: usize, idx: usize) -> (usize, usize) {
    let q = len / parts;
    let rem = len % parts;
    let start = idx * q + if idx < rem { idx } else { rem };
    let width = q + if idx < rem { 1 } else { 0 };

    (start, start + width)
}

/// Active contiguous pencil orientation held by each rank in [`super::DistributedPencilGrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PencilAxis {
    /// Z-pencils: local storage is row-major `[x_local][y_local][z]` with full contiguous `z`.
    Z,
    /// Y-pencils: local storage is row-major `[x_local][z_local][y]` with full contiguous `y`.
    Y,
    /// X-pencils: local storage is row-major `[y_local][z_local][x]` with full contiguous `x`.
    X,
}

/// Global 3D half-open bounding box `[x0..x1) × [y0..y1) × [z0..z1)` owned by a single rank in a
/// given [`PencilAxis`] orientation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PencilBox {
    /// Global X index range `(start, end)`.
    pub x: (usize, usize),
    /// Global Y index range `(start, end)`.
    pub y: (usize, usize),
    /// Global Z index range `(start, end)`.
    pub z: (usize, usize),
    /// Active contiguous pencil orientation.
    pub axis: PencilAxis,
}

impl PencilBox {
    /// Local extent along X (`x.1 - x.0`).
    #[must_use]
    #[inline]
    pub const fn nx_local(self) -> usize {
        self.x.1 - self.x.0
    }

    /// Local extent along Y (`y.1 - y.0`).
    #[must_use]
    #[inline]
    pub const fn ny_local(self) -> usize {
        self.y.1 - self.y.0
    }

    /// Local extent along Z (`z.1 - z.0`).
    #[must_use]
    #[inline]
    pub const fn nz_local(self) -> usize {
        self.z.1 - self.z.0
    }

    /// Total complex elements owned locally by this rank in this orientation.
    #[must_use]
    #[inline]
    pub const fn len(self) -> usize {
        self.nx_local() * self.ny_local() * self.nz_local()
    }

    /// Returns `true` if this rank's local shard is empty (`len() == 0`).
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Map local 3D offsets `(lx, ly, lz)` into the linear offset inside the rank's contiguous
    /// pencil buffer.
    #[must_use]
    #[inline]
    pub const fn linear_index(self, lx: usize, ly: usize, lz: usize) -> usize {
        match self.axis {
            PencilAxis::Z => (lx * self.ny_local() + ly) * self.nz_local() + lz,
            PencilAxis::Y => (lx * self.nz_local() + lz) * self.ny_local() + ly,
            PencilAxis::X => (ly * self.nz_local() + lz) * self.nx_local() + lx,
        }
    }

    /// Convert local offsets `(lx, ly, lz)` to global `(gx, gy, gz)` coordinates.
    #[must_use]
    #[inline]
    pub const fn global_coords(self, lx: usize, ly: usize, lz: usize) -> (usize, usize, usize) {
        (self.x.0 + lx, self.y.0 + ly, self.z.0 + lz)
    }

    /// Map global coordinates `(gx, gy, gz)` to the local linear index if owned by this box.
    #[must_use]
    #[inline]
    pub const fn locate_global(self, gx: usize, gy: usize, gz: usize) -> Option<usize> {
        if gx >= self.x.0
            && gx < self.x.1
            && gy >= self.y.0
            && gy < self.y.1
            && gz >= self.z.0
            && gz < self.z.1
        {
            Some(self.linear_index(gx - self.x.0, gy - self.y.0, gz - self.z.0))
        } else {
            None
        }
    }
}

/// 2D Cartesian `px × py` processor grid topology for distributed-ownership 2D/3D Pencil FFTs.
///
/// Each rank `r in 0..px*py` maps to `(rx, ry) = (r / py, r % py)` and holds **only** its local
/// pencil shard:
/// - [`PencilAxis::Z`]: `X_px[rx] × Y_py[ry] × [0..nz)` (full contiguous `Z`)
/// - [`PencilAxis::Y`]: `X_px[rx] × [0..ny) × Z_py[ry]` (full contiguous `Y`)
/// - [`PencilAxis::X`]: `[0..nx) × Y_px[rx] × Z_py[ry]` (full contiguous `X`)
///
/// Row transposes (`Z <-> Y`) communicate **strictly within** each row of `py` peers (`rx` fixed);
/// column transposes (`Y <-> X`) communicate **strictly within** each column of `px` peers (`ry`
/// fixed).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PencilTopology {
    nx: usize,
    ny: usize,
    nz: usize,
    px: usize,
    py: usize,
}

impl PencilTopology {
    /// Construct a 3D pencil decomposition topology for global grid `(nx, ny, nz)` distributed
    /// across a `px × py` Cartesian rank grid.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if any dimension or grid factor is `0` or total
    /// element count overflows `usize`.
    pub fn new_3d(
        nx: usize,
        ny: usize,
        nz: usize,
        px: usize,
        py: usize,
    ) -> Result<Self, DistributedFftError> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FftError::ZeroLength.into());
        }

        if px == 0 || py == 0 {
            return Err(FftError::InvalidParameter {
                message: "PencilTopology px and py must both be >= 1".into(),
            }
            .into());
        }

        let _ = nx
            .checked_mul(ny)
            .and_then(|p| p.checked_mul(nz))
            .ok_or(FftError::SizeOverflow)?;
        let _ = px.checked_mul(py).ok_or(FftError::SizeOverflow)?;

        Ok(Self { nx, ny, nz, px, py })
    }

    /// Construct a 2D slab/pencil decomposition topology for a 2D `(nx, ny)` grid distributed
    /// across `num_ranks` ranks (`px = num_ranks`, `py = 1`, `nz = 1`).
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if `nx == 0`, `ny == 0`, or `num_ranks == 0`.
    pub fn new_2d(nx: usize, ny: usize, num_ranks: usize) -> Result<Self, DistributedFftError> {
        Self::new_3d(nx, ny, 1, num_ranks, 1)
    }

    /// Global 3D grid dimensions `(nx, ny, nz)` (`nz == 1` for 2D grids).
    #[must_use]
    #[inline]
    pub const fn global_shape(self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// Total global elements `nx * ny * nz`.
    #[must_use]
    #[inline]
    pub const fn global_len(self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Cartesian processor grid dimensions `(px, py)`.
    #[must_use]
    #[inline]
    pub const fn proc_grid(self) -> (usize, usize) {
        (self.px, self.py)
    }

    /// Total number of ranks `px * py`.
    #[must_use]
    #[inline]
    pub const fn num_ranks(self) -> usize {
        self.px * self.py
    }

    /// Convert linear `rank` (`0..px*py`) into 2D Cartesian coordinates `(rx, ry)`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if `rank >= num_ranks()`.
    #[inline]
    pub fn coords_of(self, rank: usize) -> Result<(usize, usize), DistributedFftError> {
        if rank >= self.num_ranks() {
            return Err(FftError::InvalidParameter {
                message: format!(
                    "rank {rank} out of bounds for {}x{} pencil grid",
                    self.px, self.py
                ),
            }
            .into());
        }

        Ok((rank / self.py, rank % self.py))
    }

    /// Convert 2D Cartesian coordinates `(rx, ry)` into linear `rank = rx * py + ry`.
    #[must_use]
    #[inline]
    pub const fn rank_of(self, rx: usize, ry: usize) -> usize {
        rx * self.py + ry
    }

    /// Global bounding box owned by `rank` in orientation `axis`.
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if `rank >= num_ranks()`.
    pub fn box_for_rank(
        self,
        rank: usize,
        axis: PencilAxis,
    ) -> Result<PencilBox, DistributedFftError> {
        let (rx, ry) = self.coords_of(rank)?;
        Ok(self.box_for_coords(rx, ry, axis))
    }

    /// Global bounding box owned by Cartesian rank `(rx, ry)` in orientation `axis`.
    #[must_use]
    #[inline]
    pub const fn box_for_coords(self, rx: usize, ry: usize, axis: PencilAxis) -> PencilBox {
        match axis {
            PencilAxis::Z => PencilBox {
                x: partition_bounds(self.nx, self.px, rx),
                y: partition_bounds(self.ny, self.py, ry),
                z: (0, self.nz),
                axis: PencilAxis::Z,
            },
            PencilAxis::Y => PencilBox {
                x: partition_bounds(self.nx, self.px, rx),
                y: (0, self.ny),
                z: partition_bounds(self.nz, self.py, ry),
                axis: PencilAxis::Y,
            },
            PencilAxis::X => PencilBox {
                x: (0, self.nx),
                y: partition_bounds(self.ny, self.px, rx),
                z: partition_bounds(self.nz, self.py, ry),
                axis: PencilAxis::X,
            },
        }
    }

    /// Maximum local complex element count required by `rank` across all three orientations
    /// (`max(Z.len, Y.len, X.len)`).
    ///
    /// # Errors
    ///
    /// Returns [`DistributedFftError::Fft`] if `rank >= num_ranks()`.
    pub fn max_local_elems(self, rank: usize) -> Result<usize, DistributedFftError> {
        let (rx, ry) = self.coords_of(rank)?;
        let z_len = self.box_for_coords(rx, ry, PencilAxis::Z).len();
        let y_len = self.box_for_coords(rx, ry, PencilAxis::Y).len();
        let x_len = self.box_for_coords(rx, ry, PencilAxis::X).len();

        Ok(z_len.max(y_len).max(x_len))
    }

    /// Maximum single micro-batch packet payload size in bytes across any peer exchange in this
    /// topology for elements of size `elem_bytes` and `micro_batches >= 1`.
    #[must_use]
    pub fn max_packet_bytes(self, elem_bytes: usize, micro_batches: usize) -> usize {
        let mb = micro_batches.max(1);
        let max_nx_px = self.nx.div_ceil(self.px);
        let max_ny_py = self.ny.div_ceil(self.py);
        let max_ny_px = self.ny.div_ceil(self.px);
        let max_nz_py = self.nz.div_ceil(self.py);

        // Conservative upper bound covering all 4 transpose directions even when one axis == 1.
        let zy = max_nx_px.div_ceil(mb) * max_ny_py * max_nz_py;
        let zy_alt = max_nx_px * max_ny_py.div_ceil(mb) * max_nz_py;
        let yx = max_nx_px.div_ceil(mb) * max_ny_px * max_nz_py;
        let yx_alt = max_nx_px * max_ny_px * max_nz_py.div_ceil(mb);
        let xy = max_nx_px * max_ny_px.div_ceil(mb) * max_nz_py;
        let yz = max_nx_px.div_ceil(mb) * max_ny_py * max_nz_py;

        let max_elems = zy.max(zy_alt).max(yx).max(yx_alt).max(xy).max(yz).max(1);

        max_elems.saturating_mul(elem_bytes)
    }

    /// Theoretical total off-rank peer-to-peer wire bytes sent across all ranks for a single
    /// 2-transpose 3D FFT (`Z -> Y -> X`) with `elem_bytes` per complex element.
    #[must_use]
    pub fn theoretical_p2p_wire_bytes(self, elem_bytes: usize) -> usize {
        let mut total_elems = 0_usize;

        for rx in 0..self.px {
            for ry in 0..self.py {
                let bz = self.box_for_coords(rx, ry, PencilAxis::Z);
                let by = self.box_for_coords(rx, ry, PencilAxis::Y);
                let bx = self.box_for_coords(rx, ry, PencilAxis::X);

                // Z -> Y remote elements received by (rx, ry)
                total_elems += by.nx_local() * by.nz_local() * (self.ny - bz.ny_local());
                // Y -> X remote elements received by (rx, ry)
                total_elems += bx.ny_local() * bx.nz_local() * (self.nx - by.nx_local());
            }
        }

        total_elems * elem_bytes
    }

    /// Theoretical hub-and-spoke wire bytes transferred by a 3-phase coordinator-mediated pencil
    /// FFT (`6 * nx * ny * nz * elem_bytes`, sending + receiving all elements per phase).
    #[must_use]
    pub const fn hub_and_spoke_wire_bytes(self, elem_bytes: usize) -> usize {
        6 * self.global_len() * elem_bytes
    }
}

/// Configuration for [`super::DistributedPencilGrid`] execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PencilConfig {
    /// Number of pipelined micro-batches per axis phase (`>= 1`, default `4`).
    ///
    /// While micro-batch `k` executes local 1D FFTs along the active axis, micro-batch `k - 1`'s
    /// transposed sub-brick packets exchange concurrently with peer ranks over [`super::PeerTransport`].
    pub micro_batches: usize,
}

impl Default for PencilConfig {
    fn default() -> Self {
        Self { micro_batches: 4 }
    }
}

impl PencilConfig {
    /// Create a pencil FFT configuration with `micro_batches` pipelined slices per phase
    /// (clamped to `>= 1`).
    #[must_use]
    pub const fn new(micro_batches: usize) -> Self {
        Self {
            micro_batches: if micro_batches == 0 { 1 } else { micro_batches },
        }
    }
}

/// Per-rank telemetry returned by [`super::DistributedPencilGrid`] transforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PencilStats {
    /// Number of 1D FFT axis sweeps executed (`3` for 3D, `2` for 2D).
    pub axis_sweeps: usize,
    /// Number of peer-to-peer `alltoallv` transpose phases executed (`<= 2` for `Z -> Y -> X`).
    pub transpose_phases: usize,
    /// Number of off-rank packets sent by this rank during the transform.
    pub packets_sent: usize,
    /// Number of off-rank packets received by this rank during the transform.
    pub packets_received: usize,
    /// Number of incoming peer packets received & unpacked opportunistically **while** local
    /// micro-batch FFT computation was still in flight (comm–compute overlap counter).
    pub overlapped_receives: usize,
    /// Off-rank payload bytes sent by this rank during the transform.
    pub wire_bytes_sent: u64,
    /// Off-rank payload bytes received by this rank during the transform.
    pub wire_bytes_received: u64,
}
