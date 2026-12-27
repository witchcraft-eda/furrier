//! 3D complex-to-complex and real-to-complex FFT plans over row-major `(d0, d1, d2)` volumes.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::plan2d::{
    padded_trans_stride, transpose_complex_strided_from_uninit, transpose_complex_strided_uninit,
};
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftPlan2D, FftWorkspace, RfftPlan2D};

/// Number of adjacent plane elements gathered together per axis-0 pass for cache-line efficiency.
const AXIS0_BLOCK: usize = 8;

/// Transform along axis 0 (length `d0`) of a `(d0, plane)` complex buffer in cache-friendly blocks,
/// using a padded fiber stride to avoid power-of-two L1 cache-set aliasing and fusing optional scaling.
pub(crate) fn process_axis0_blocked<F: Float>(
    plan0: &FftPlan<F>,
    data: &mut [Complex<F>],
    d0: usize,
    plane: usize,
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    if d0 <= 1 || plane == 0 {
        if let Some(s) = scale {
            crate::kernels::scale_slice(data, s);
        }
        return;
    }

    let block = AXIS0_BLOCK.min(plane);
    let stride = padded_trans_stride(d0);
    let (buf_uninit, rest) = stack.make_uninit::<Complex<F>>(block * stride);

    let mut c0 = 0;
    while c0 < plane {
        let cnt = block.min(plane - c0);

        transpose_complex_strided_uninit(
            &data[c0..],
            plane,
            &mut buf_uninit[..cnt * stride],
            stride,
            d0,
            cnt,
        );

        for b in 0..cnt {
            // SAFETY: `transpose_complex_strided_uninit` initialized `buf_uninit[b * stride .. + d0]`.
            let line =
                unsafe { assume_init_slice_mut(&mut buf_uninit[b * stride..b * stride + d0]) };
            plan0.process_scaled_unchecked(line, direction, scale, rest);
        }

        // SAFETY: `buf_uninit[b * stride .. + d0]` is initialized for all `b < cnt`.
        unsafe {
            transpose_complex_strided_from_uninit(
                &buf_uninit[..cnt * stride],
                stride,
                &mut data[c0..],
                plane,
                cnt,
                d0,
            );
        }

        c0 += cnt;
    }
}

/// Precomputed 3D complex-to-complex FFT plan for a row-major `(d0, d1, d2)` volume.
///
/// Indexing follows standard row-major order: `index(i, j, k) = (i * d1 + j) * d2 + k`.
/// Transforms are unnormalized; use [`Self::inverse_normalized_with_stack`] or
/// [`Self::inverse_normalized_in_place`] to divide by `d0 * d1 * d2`.
#[derive(Clone, Debug)]
pub struct FftPlan3D<F: Float> {
    d0: usize,
    d1: usize,
    d2: usize,
    axis0_plan: Arc<FftPlan<F>>,
    plane_plan: Arc<FftPlan2D<F>>,
}

impl<F: Float> FftPlan3D<F> {
    /// Construct a 3D complex FFT plan for `(d0, d1, d2)` with all dimensions `>= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or
    /// [`FftError::SizeOverflow`] if `d0 * d1 * d2` overflows `usize`.
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, FftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength);
        }

        let axis0_plan = Arc::new(FftPlan::new(d0)?);
        let plane_plan = Arc::new(FftPlan2D::new(d1, d2)?);

        Self::from_plans(axis0_plan, plane_plan)
    }

    /// Construct a 3D complex FFT plan consulting a host-calibrated [`crate::FftWisdom`] table
    /// (works in `no_std + alloc`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or [`FftError::SizeOverflow`]
    /// if dimensions overflow `usize`.
    pub fn with_wisdom(
        d0: usize,
        d1: usize,
        d2: usize,
        wisdom: &crate::FftWisdom,
    ) -> Result<Self, FftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength);
        }

        let axis0_plan = Arc::new(FftPlan::with_wisdom(d0, wisdom)?);
        let plane_plan = Arc::new(FftPlan2D::with_wisdom(d1, d2, wisdom)?);

        Self::from_plans(axis0_plan, plane_plan)
    }

    /// Construct a 3D complex FFT plan directly from pre-built axis-0 (`d0`) and `(d1, d2)` plane
    /// subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or [`FftError::SizeOverflow`]
    /// if `d0 * d1 * d2` overflows `usize`.
    pub fn from_plans(
        axis0_plan: Arc<FftPlan<F>>,
        plane_plan: Arc<FftPlan2D<F>>,
    ) -> Result<Self, FftError> {
        let d0 = axis0_plan.len();
        let (d1, d2) = plane_plan.shape();
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength);
        }

        d0.checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;

        Ok(Self {
            d0,
            d1,
            d2,
            axis0_plan,
            plane_plan,
        })
    }

    /// Borrow the 1D plan applied along axis 0 (length `d0`).
    #[must_use]
    #[inline]
    pub fn axis0_plan(&self) -> &FftPlan<F> {
        &self.axis0_plan
    }

    /// Borrow the 2D plan applied across each `(d1, d2)` plane.
    #[must_use]
    #[inline]
    pub fn plane_plan(&self) -> &FftPlan2D<F> {
        &self.plane_plan
    }

    /// Volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total element count `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false` since valid plans have non-zero dimensions.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.axis0_plan.estimated_bytes() + self.plane_plan.estimated_bytes()
    }

    /// Scratch requirement for [`Self::process_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        let plane = self.d1 * self.d2;

        let axis0_req = if self.d0 <= 1 {
            StackReq::EMPTY
        } else {
            let block = AXIS0_BLOCK.min(plane);
            StackReq::new::<Complex<F>>(block * padded_trans_stride(self.d0))
                .and(self.axis0_plan.scratch_req())
        };

        StackReq::any_of(&[self.plane_plan.scratch_req(), axis0_req])
    }

    /// Execute an in-place 3D complex FFT on a contiguous row-major `(d0, d1, d2)` slice.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_scaled_with_stack(data, direction, None, stack)
    }

    fn process_scaled_with_stack(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let total = self.len();
        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let plane = self.d1 * self.d2;
        for slice in data.chunks_exact_mut(plane) {
            self.plane_plan
                .process_with_stack(slice, direction, stack)?;
        }

        process_axis0_blocked(
            &self.axis0_plan,
            data,
            self.d0,
            plane,
            direction,
            scale,
            stack,
        );

        Ok(())
    }

    /// Execute an in-place forward 3D FFT using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn forward_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse 3D FFT using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn inverse_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, Direction::Inverse, stack)
    }

    /// Execute a `1 / (d0 * d1 * d2)`-scaled in-place inverse 3D FFT using caller-owned scratch
    /// (fuses scaling into the axis-0 fiber pass).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let scale = F::from_f64(1.0 / (self.len() as f64));
        self.process_scaled_with_stack(data, Direction::Inverse, Some(scale), stack)
    }

    /// Execute an in-place 3D FFT in `direction` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(data, direction, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an in-place forward 3D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn forward_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an unnormalized in-place inverse 3D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn inverse_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Execute a normalized inverse 3D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating in-place 3D FFT in `direction`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(data, direction, MemStack::new(&mut mem))
    }

    /// Convenience allocating in-place forward 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.forward_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating unnormalized in-place inverse 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating `1 / (d0 * d1 * d2)`-scaled in-place inverse 3D FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_normalized_with_stack(data, MemStack::new(&mut mem))
    }

    /// Convenience allocating forward 3D FFT returning a new `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 3D FFT returning a new `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating normalized inverse 3D FFT returning a new `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }
}

/// Precomputed 3D real-to-complex FFT plan for a row-major `(d0, d1, d2)` real volume.
///
/// Maps `(d0, d1, d2)` real samples to `(d0, d1, d2 / 2 + 1)` Hermitian complex bins
/// (and back).
#[derive(Clone, Debug)]
pub struct RfftPlan3D<F: Float> {
    d0: usize,
    d1: usize,
    d2: usize,
    axis0_plan: Arc<FftPlan<F>>,
    plane_plan: Arc<RfftPlan2D<F>>,
}

impl<F: Float> RfftPlan3D<F> {
    /// Construct a 3D real-to-complex FFT plan for `(d0, d1, d2)` with all dimensions `>= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or
    /// [`FftError::SizeOverflow`] if `d0 * d1 * d2` or internal scratch dimensions overflow `usize`.
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, FftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength);
        }

        let axis0_plan = Arc::new(FftPlan::new(d0)?);
        let plane_plan = Arc::new(RfftPlan2D::new(d1, d2)?);

        Self::from_plans(axis0_plan, plane_plan)
    }

    /// Construct a 3D real-to-complex FFT plan consulting a host-calibrated [`crate::FftWisdom`]
    /// table (works in `no_std + alloc`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or [`FftError::SizeOverflow`]
    /// if dimensions overflow `usize`.
    pub fn with_wisdom(
        d0: usize,
        d1: usize,
        d2: usize,
        wisdom: &crate::FftWisdom,
    ) -> Result<Self, FftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength);
        }

        let axis0_plan = Arc::new(FftPlan::with_wisdom(d0, wisdom)?);
        let plane_plan = Arc::new(RfftPlan2D::with_wisdom(d1, d2, wisdom)?);

        Self::from_plans(axis0_plan, plane_plan)
    }

    /// Construct a 3D real-to-complex FFT plan directly from pre-built axis-0 ([`FftPlan`]) and
    /// `(d1, d2)` plane ([`RfftPlan2D`]) subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if any dimension is zero, or [`FftError::SizeOverflow`]
    /// if `d0 * d1 * d2` overflows `usize`.
    pub fn from_plans(
        axis0_plan: Arc<FftPlan<F>>,
        plane_plan: Arc<RfftPlan2D<F>>,
    ) -> Result<Self, FftError> {
        let d0 = axis0_plan.len();
        let (d1, d2) = plane_plan.shape();
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength);
        }

        d0.checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;

        Ok(Self {
            d0,
            d1,
            d2,
            axis0_plan,
            plane_plan,
        })
    }

    /// Real volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Total real element count `d0 * d1 * d2`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.d0 * self.d1 * self.d2
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Hermitian spectrum dimensions `(d0, d1, d2 / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2 / 2 + 1)
    }

    /// Total Hermitian complex half-spectrum element count `d0 * d1 * (d2 / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.d0 * self.d1 * (self.d2 / 2 + 1)
    }

    /// Borrow the 1D complex plan applied along axis 0 (length `d0`).
    #[must_use]
    #[inline]
    pub fn axis0_plan(&self) -> &FftPlan<F> {
        &self.axis0_plan
    }

    /// Borrow the 2D real plan applied across each `(d1, d2)` plane.
    #[must_use]
    #[inline]
    pub fn plane_plan(&self) -> &RfftPlan2D<F> {
        &self.plane_plan
    }

    /// Scratch requirement for [`Self::forward_with_stack`].
    #[must_use]
    #[inline]
    pub fn forward_scratch_req(&self) -> StackReq {
        let (_, _, sc) = self.spectrum_shape();
        let spec_plane = self.d1 * sc;

        let axis0_req = if self.d0 <= 1 {
            StackReq::EMPTY
        } else {
            let block = AXIS0_BLOCK.min(spec_plane);
            StackReq::new::<Complex<F>>(block * padded_trans_stride(self.d0))
                .and(self.axis0_plan.scratch_req())
        };

        StackReq::any_of(&[self.plane_plan.forward_scratch_req(), axis0_req])
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>() + self.axis0_plan.estimated_bytes() + self.plane_plan.estimated_bytes()
    }

    /// Scratch requirement for [`Self::inverse_with_stack`] and [`Self::inverse_normalized_with_stack`].
    #[must_use]
    #[inline]
    pub fn inverse_scratch_req(&self) -> StackReq {
        let (_, _, sc) = self.spectrum_shape();
        let spec_plane = self.d1 * sc;
        let spec_len = self.d0 * spec_plane;

        if self.d0 <= 1 {
            return self.plane_plan.inverse_scratch_req();
        }

        let work = StackReq::new::<Complex<F>>(spec_len);
        let block = AXIS0_BLOCK.min(spec_plane);
        let axis0_req = StackReq::new::<Complex<F>>(block * padded_trans_stride(self.d0))
            .and(self.axis0_plan.scratch_req());
        let inner = StackReq::any_of(&[self.plane_plan.inverse_scratch_req(), axis0_req]);

        work.and(inner)
    }

    /// Forward 3D real-to-complex FFT: `(d0 * d1 * d2)` real -> `(d0 * d1 * (d2/2 + 1))` complex.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or `output.len()`
    /// does not match `self.spectrum_shape()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::forward_scratch_req`].
    pub fn forward_with_stack(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let real_plane = self.d1 * self.d2;
        let real_len = self.d0 * real_plane;
        let (_, _, sc) = self.spectrum_shape();
        let spec_plane = self.d1 * sc;
        let spec_len = self.d0 * spec_plane;

        if input.len() != real_len {
            return Err(FftError::LengthMismatch {
                expected: real_len,
                actual: input.len(),
            });
        }

        if output.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.forward_scratch_req())?;

        for (in_plane, out_plane) in input
            .chunks_exact(real_plane)
            .zip(output.chunks_exact_mut(spec_plane))
        {
            self.plane_plan
                .forward_with_stack(in_plane, out_plane, stack)?;
        }

        process_axis0_blocked(
            &self.axis0_plan,
            output,
            self.d0,
            spec_plane,
            Direction::Forward,
            None,
            stack,
        );

        Ok(())
    }

    /// Unnormalized inverse 3D complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`, or [`FftError::ScratchTooSmall`]
    /// if `stack` cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.inverse_scaled_with_stack(spectrum, output, None, stack)
    }

    /// Normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex-to-real FFT
    /// (fuses scaling into the axis-0 pass).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`, or [`FftError::ScratchTooSmall`]
    /// if `stack` cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let scale = F::from_f64(1.0 / ((self.d0 * self.d1 * self.d2) as f64));
        self.inverse_scaled_with_stack(spectrum, output, Some(scale), stack)
    }

    fn inverse_scaled_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        scale: Option<F>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let real_plane = self.d1 * self.d2;
        let real_len = self.d0 * real_plane;
        let (_, _, sc) = self.spectrum_shape();
        let spec_plane = self.d1 * sc;
        let spec_len = self.d0 * spec_plane;

        if spectrum.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            });
        }

        if output.len() != real_len {
            return Err(FftError::LengthMismatch {
                expected: real_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.inverse_scratch_req())?;

        if self.d0 == 1 {
            return match scale {
                Some(_) => self
                    .plane_plan
                    .inverse_normalized_with_stack(spectrum, output, stack),
                None => self.plane_plan.inverse_with_stack(spectrum, output, stack),
            };
        }

        let (work_uninit, rest) = stack.make_uninit::<Complex<F>>(spec_len);
        for (dst, &src) in work_uninit.iter_mut().zip(spectrum.iter()) {
            dst.write(src);
        }

        // SAFETY: every slot `0..spec_len` of `work_uninit` was initialized above.
        let work = unsafe { assume_init_slice_mut(work_uninit) };

        process_axis0_blocked(
            &self.axis0_plan,
            work,
            self.d0,
            spec_plane,
            Direction::Inverse,
            scale,
            rest,
        );

        for (spec_p, out_p) in work
            .chunks_exact(spec_plane)
            .zip(output.chunks_exact_mut(real_plane))
        {
            self.plane_plan.inverse_with_stack(spec_p, out_p, rest)?;
        }

        Ok(())
    }

    /// Forward 3D real-to-complex FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or `output.len()`
    /// does not match `self.spectrum_shape()`.
    #[inline]
    pub fn forward_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(
            input,
            output,
            workspace.stack_for(self.forward_scratch_req()),
        )
    }

    /// Unnormalized inverse 3D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`.
    #[inline]
    pub fn inverse_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(
            spectrum,
            output,
            workspace.stack_for(self.inverse_scratch_req()),
        )
    }

    /// Normalized (`1 / (d0 * d1 * d2)`) inverse 3D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()` or `output.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(
            spectrum,
            output,
            workspace.stack_for(self.inverse_scratch_req()),
        )
    }

    /// Convenience allocating forward 3D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len() {
            return Err(FftError::LengthMismatch {
                expected: self.len(),
                actual: input.len(),
            });
        }

        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len()];
        let mut mem = alloc_scratch_buffer(self.forward_scratch_req());
        self.forward_with_stack(input, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 3D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()`.
    pub fn inverse(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.d0 * self.d1 * self.d2];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating normalized inverse 3D RFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len()` does not match
    /// `self.spectrum_shape()`.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.d0 * self.d1 * self.d2];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_normalized_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }
}
