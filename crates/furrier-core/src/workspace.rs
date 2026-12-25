//! Reusable, monotonically growing scratch workspace for zero-allocation FFT execution.

use core::fmt;

use dyn_stack::{MemBuffer, MemStack, StackReq};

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
            buf: MemBuffer::new(req),
            align: req.align_bytes().max(1),
        }
    }

    /// Ensure the workspace can satisfy `req`, growing its backing buffer if needed.
    pub fn ensure(&mut self, req: StackReq) {
        if req.size_bytes() == 0 {
            return;
        }

        let fits = MemStack::new(&mut self.buf).can_hold(req);
        if !fits {
            let new_size = self.buf.len().max(req.size_bytes());
            let new_align = self.align.max(req.align_bytes());
            self.buf = MemBuffer::new(StackReq::new_aligned::<u8>(new_size, new_align));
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
