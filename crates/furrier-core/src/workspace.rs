//! Reusable, monotonically growing scratch workspace for zero-allocation FFT execution.

use core::fmt;

use dyn_stack::{MemBuffer, MemStack, StackReq};

/// Minimum scratch buffer size (`2 MiB`) eligible for Linux `MADV_HUGEPAGE` advisory hints.
#[cfg(all(feature = "std", target_os = "linux", not(miri)))]
const HUGEPAGE_ADVISORY_MIN_BYTES: usize = 2 * 1024 * 1024;

/// Advise the Linux kernel (`MADV_HUGEPAGE`) to back large (`>= 2 MiB`) owned scratch allocations
/// with 2 MiB transparent huge pages, reducing L2 DTLB misses on `1M..4M` 1D and `2048x2048` 2D
/// transposes. Best-effort and infallible: errors are silently ignored.
#[inline]
pub(crate) fn advise_hugepage_buffer(buf: &mut MemBuffer) {
    #[cfg(all(feature = "std", target_os = "linux", not(miri)))]
    {
        const PAGE_SIZE: usize = 4096;
        const MADV_HUGEPAGE: core::ffi::c_int = 14;

        unsafe extern "C" {
            fn madvise(
                addr: *mut core::ffi::c_void,
                length: usize,
                advice: core::ffi::c_int,
            ) -> core::ffi::c_int;
        }

        let len = buf.len();
        if len < HUGEPAGE_ADVISORY_MIN_BYTES {
            return;
        }

        let start = buf.as_mut_ptr() as usize;
        let end = start.saturating_add(len);
        // Align strictly inward to whole 4 KiB pages so `madvise` only ever hints pages
        // wholly contained within this owned `MemBuffer` allocation.
        let aligned_start = start.saturating_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let aligned_end = end & !(PAGE_SIZE - 1);
        if aligned_end > aligned_start {
            // SAFETY: `aligned_start..aligned_end` is a page-aligned subrange strictly inside
            // the live owned `buf` allocation, and `MADV_HUGEPAGE` is a read/write-preserving
            // advisory placement hint that never invalidates buffer memory or borrows.
            let _ = unsafe {
                madvise(
                    aligned_start as *mut core::ffi::c_void,
                    aligned_end - aligned_start,
                    MADV_HUGEPAGE,
                )
            };
        }
    }

    #[cfg(not(all(feature = "std", target_os = "linux", not(miri))))]
    {
        let _ = buf;
    }
}

/// Allocate a [`MemBuffer`] for `req`, applying a Linux `MADV_HUGEPAGE` advisory hint when
/// the buffer is at least `2 MiB`.
#[inline]
pub(crate) fn alloc_scratch_buffer(req: StackReq) -> MemBuffer {
    let mut buf = MemBuffer::new(req);
    advise_hugepage_buffer(&mut buf);
    buf
}

/// Monotonically growing scratch workspace for zero-allocation FFT execution.
///
/// Pass `&mut FftWorkspace` to `*_with` plan methods (or call [`Self::stack_for`] with any
/// `*_with_stack` API) to amortize scratch allocations across repeated transforms of varying
/// sizes and types without manually managing [`StackReq`], [`MemBuffer`], and [`MemStack`].
///
/// ```rust
/// use furrier_core::{Complex64, FftPlan, FftWorkspace};
///
/// let plan = FftPlan::<f64>::new(256).unwrap();
/// let mut ws = FftWorkspace::new();
/// let mut buf = vec![Complex64::new(1.0, 0.0); 256];
/// plan.forward_with(&mut buf, &mut ws).unwrap();
/// plan.inverse_normalized_with(&mut buf, &mut ws).unwrap();
/// ```
pub struct FftWorkspace {
    buf: MemBuffer,
    align: usize,
}

impl Default for FftWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for FftWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FftWorkspace")
            .field("capacity_bytes", &self.buf.len())
            .field("align", &self.align)
            .finish()
    }
}

impl FftWorkspace {
    /// Create an empty workspace with zero initial heap allocation.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: MemBuffer::new(StackReq::EMPTY),
            align: 1,
        }
    }

    /// Create a workspace pre-allocated to satisfy `req`.
    #[must_use]
    pub fn with_req(req: StackReq) -> Self {
        Self {
            buf: alloc_scratch_buffer(req),
            align: req.align_bytes().max(1),
        }
    }

    /// Create a workspace pre-allocated with at least `bytes` of 64-byte-aligned scratch capacity.
    #[must_use]
    pub fn with_capacity_bytes(bytes: usize) -> Self {
        const DEFAULT_ALIGN: usize = 64;

        if bytes == 0 {
            return Self::new();
        }

        Self::with_req(StackReq::new_aligned::<u8>(bytes, DEFAULT_ALIGN))
    }

    /// Ensure the workspace can satisfy `req`, growing its backing buffer geometrically if needed
    /// so monotonically increasing sizes amortize to `O(1)` reallocations.
    pub fn ensure(&mut self, req: StackReq) {
        if req.size_bytes() == 0 {
            return;
        }

        let fits = MemStack::new(&mut self.buf).can_hold(req);
        if !fits {
            let grown = self.buf.len().saturating_mul(2);
            let new_size = req.size_bytes().max(grown);
            let new_align = self.align.max(req.align_bytes());
            self.buf = alloc_scratch_buffer(StackReq::new_aligned::<u8>(new_size, new_align));
            self.align = new_align;
        }
    }

    /// Ensure the workspace satisfies `req` and return a fresh [`MemStack`] slice over it.
    #[inline]
    pub fn stack_for(&mut self, req: StackReq) -> &mut MemStack {
        self.ensure(req);
        MemStack::new(&mut self.buf)
    }

    /// Borrow the underlying [`MemStack`] directly without resizing.
    #[inline]
    pub fn stack_mut(&mut self) -> &mut MemStack {
        MemStack::new(&mut self.buf)
    }

    /// Current backing buffer capacity in bytes.
    #[must_use]
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.buf.len()
    }

    /// Release the backing allocation, resetting capacity to `0`.
    pub fn clear(&mut self) {
        self.buf = MemBuffer::new(StackReq::EMPTY);
        self.align = 1;
    }
}
