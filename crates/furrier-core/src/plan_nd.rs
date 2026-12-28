//! Arbitrary-rank N-dimensional complex (`FftPlanNd`) and real-to-complex (`RfftPlanNd`)
//! row-major FFT plans with optional axis-selective execution.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels;
use crate::plan1d::check_stack;
use crate::plan2d::padded_trans_stride;
use crate::plan3d::process_axis0_blocked;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace, Normalization, RfftPlan};

/// Maximum adjacent fiber block size used by [`process_axis0_blocked`].
const AXIS_BLOCK: usize = 8;

/// Compute the checked product of a non-empty dimension slice, rejecting zeros and overflow.
fn checked_shape_len(shape: &[usize]) -> Result<usize, FftError> {
    if shape.is_empty() {
        return Err(FftError::ZeroLength);
    }

    let mut total = 1usize;
    for &d in shape {
        if d == 0 {
            return Err(FftError::ZeroLength);
        }

        total = total.checked_mul(d).ok_or(FftError::SizeOverflow)?;
    }

    Ok(total)
}

/// Scratch requirement for transforming along a single non-contiguous axis `(dim, inner)`.
fn axis_scratch_req<F: Float>(plan: &FftPlan<F>, dim: usize, inner: usize) -> StackReq {
    if dim <= 1 || inner == 0 {
        return StackReq::EMPTY;
    }

    if inner == 1 {
        return plan.scratch_req();
    }

    let block = AXIS_BLOCK.min(inner);
    let stride = padded_trans_stride(dim);

    StackReq::new::<Complex<F>>(block * stride).and(plan.scratch_req())
}

#[derive(Clone, Copy)]
struct AxisDims {
    outer: usize,
    dim: usize,
    inner: usize,
}

/// Transform all fibers along axis `ax` of a row-major N-D complex array with shape `shape`.
fn transform_axis_in_place<F: Float>(
    plan: &FftPlan<F>,
    data: &mut [Complex<F>],
    dims: AxisDims,
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let AxisDims { outer, dim, inner } = dims;

    if dim <= 1 {
        if let Some(s) = scale {
            kernels::scale_slice(data, s);
        }
        return;
    }

    if inner == 1 {
        for chunk in data.chunks_exact_mut(dim) {
            plan.process_scaled_unchecked(chunk, direction, scale, stack);
        }
        return;
    }

    let slab = dim * inner;
    for slab_slice in data.chunks_exact_mut(slab) {
        process_axis0_blocked(plan, slab_slice, dim, inner, direction, scale, stack);
    }
    debug_assert_eq!(outer * slab, data.len());
}

/// Precomputed arbitrary-rank N-dimensional complex-to-complex FFT plan over row-major arrays.
///
/// Supports transforming all axes ([`Self::new`]) or any subset of axes ([`Self::new_axes`])
/// without intermediate copies of untransformed dimensions.
///
/// ```rust
/// use furrier_core::{Complex64, FftPlanNd, FftWorkspace};
///
/// let plan = FftPlanNd::<f64>::new(&[2, 3, 4, 5]).unwrap();
/// let mut ws = FftWorkspace::new();
/// let mut data = vec![Complex64::new(1.0, 0.0); plan.len()];
/// plan.forward_with(&mut data, &mut ws).unwrap();
/// plan.inverse_normalized_with(&mut data, &mut ws).unwrap();
/// assert!((data[0].re - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct FftPlanNd<F: Float> {
    shape: Vec<usize>,
    axes: Vec<usize>,
    total_len: usize,
    transform_len: usize,
    axis_plans: Vec<FftPlan<F>>,
}

impl<F: Float> FftPlanNd<F> {
    /// Construct a full N-dimensional complex FFT plan transforming every axis of `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count overflows `usize`.
    pub fn new(shape: &[usize]) -> Result<Self, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        Self::new_axes(shape, &axes)
    }

    /// Construct a full N-dimensional complex FFT plan consulting a host-calibrated
    /// [`crate::FftWisdom`] table (works in `no_std + alloc`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count overflows `usize`.
    pub fn with_wisdom(shape: &[usize], wisdom: &crate::FftWisdom) -> Result<Self, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        Self::new_axes_with_wisdom(shape, &axes, wisdom)
    }

    /// Construct an axis-selective N-dimensional complex FFT plan consulting `wisdom`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::SizeOverflow`] if `shape` overflows `usize`.
    /// - [`FftError::InvalidParameter`] if any axis is `>= shape.len()` or duplicated.
    pub fn new_axes_with_wisdom(
        shape: &[usize],
        axes: &[usize],
        wisdom: &crate::FftWisdom,
    ) -> Result<Self, FftError> {
        let total_len = checked_shape_len(shape)?;
        let rank = shape.len();

        let mut seen = vec![false; rank];
        for &ax in axes {
            if ax >= rank {
                return Err(FftError::InvalidParameter {
                    message: format!("FFT axis {ax} is out of bounds for rank {rank}"),
                });
            }

            if seen[ax] {
                return Err(FftError::InvalidParameter {
                    message: format!("duplicate FFT axis {ax}"),
                });
            }

            seen[ax] = true;
        }

        let mut ordered_axes = axes.to_vec();
        ordered_axes.sort_unstable_by(|a, b| b.cmp(a));

        let mut transform_len = 1usize;
        let mut axis_plans = Vec::with_capacity(ordered_axes.len());

        for &ax in &ordered_axes {
            let dim = shape[ax];
            transform_len = transform_len
                .checked_mul(dim)
                .ok_or(FftError::SizeOverflow)?;
            axis_plans.push(FftPlan::with_wisdom(dim, wisdom)?);
        }

        Ok(Self {
            shape: shape.to_vec(),
            axes: ordered_axes,
            total_len,
            transform_len,
            axis_plans,
        })
    }

    /// Construct an axis-selective N-dimensional complex FFT plan transforming only `axes`
    /// of a row-major tensor with dimensions `shape`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::SizeOverflow`] if `shape` overflows `usize`.
    /// - [`FftError::InvalidParameter`] if any axis is `>= shape.len()` or duplicated.
    pub fn new_axes(shape: &[usize], axes: &[usize]) -> Result<Self, FftError> {
        let total_len = checked_shape_len(shape)?;
        let rank = shape.len();

        let mut seen = vec![false; rank];
        for &ax in axes {
            if ax >= rank {
                return Err(FftError::InvalidParameter {
                    message: format!("FFT axis {ax} is out of bounds for rank {rank}"),
                });
            }

            if seen[ax] {
                return Err(FftError::InvalidParameter {
                    message: format!("duplicate FFT axis {ax}"),
                });
            }

            seen[ax] = true;
        }

        // Order axes from innermost (largest index, unit stride) to outermost for cache locality.
        let mut ordered_axes = axes.to_vec();
        ordered_axes.sort_unstable_by(|a, b| b.cmp(a));

        let mut transform_len = 1usize;
        let mut axis_plans = Vec::with_capacity(ordered_axes.len());

        for &ax in &ordered_axes {
            let dim = shape[ax];
            transform_len = transform_len
                .checked_mul(dim)
                .ok_or(FftError::SizeOverflow)?;
            axis_plans.push(FftPlan::new(dim)?);
        }

        Ok(Self {
            shape: shape.to_vec(),
            axes: ordered_axes,
            total_len,
            transform_len,
            axis_plans,
        })
    }

    /// Tensor dimensions `[d_0, d_1, ..., d_{R-1}]`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Transformed axes (ordered from innermost to outermost).
    #[must_use]
    #[inline]
    pub fn axes(&self) -> &[usize] {
        &self.axes
    }

    /// Tensor rank `shape().len()`.
    #[must_use]
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements `prod(shape)`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.total_len
    }

    /// Always `false` since valid plans have non-zero dimensions.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    /// Product of transformed axis lengths (the inverse normalization divisor).
    #[must_use]
    #[inline]
    pub fn transform_len(&self) -> usize {
        self.transform_len
    }

    /// Internal per-axis 1D plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn axis_plans(&self) -> &[FftPlan<F>] {
        &self.axis_plans
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.shape.len() + self.axes.len()) * size_of::<usize>()
            + self
                .axis_plans
                .iter()
                .map(FftPlan::estimated_bytes)
                .sum::<usize>()
    }

    /// Scratch memory required by [`Self::process_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let mut req = StackReq::EMPTY;

        for (&ax, plan) in self.axes.iter().zip(self.axis_plans.iter()) {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();
            req = req.or(axis_scratch_req(plan, dim, inner));
        }

        req
    }

    fn process_scaled_with_stack(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if data.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        if self.axes.is_empty() {
            if let Some(s) = scale {
                kernels::scale_slice(data, s);
            }
            return Ok(());
        }

        let last_idx = self.axes.len() - 1;
        for (i, (&ax, plan)) in self.axes.iter().zip(self.axis_plans.iter()).enumerate() {
            let outer: usize = self.shape[..ax].iter().product();
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();
            let axis_scale = if i == last_idx { scale } else { None };

            transform_axis_in_place(
                plan,
                data,
                AxisDims { outer, dim, inner },
                direction,
                axis_scale,
                stack,
            );
        }

        Ok(())
    }

    /// Execute an unnormalized in-place N-D complex FFT using caller scratch `stack`.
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

    /// Execute an in-place forward N-D complex FFT using caller scratch `stack`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn forward_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_scaled_with_stack(data, Direction::Forward, None, stack)
    }

    /// Execute an unnormalized in-place inverse N-D complex FFT using caller scratch `stack`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn inverse_with_stack(
        &self,
        data: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_scaled_with_stack(data, Direction::Inverse, None, stack)
    }

    /// Execute a normalized (`1 / transform_len`) in-place inverse N-D complex FFT using `stack`.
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
        let scale = F::from_f64(1.0 / (self.transform_len as f64));
        self.process_scaled_with_stack(data, Direction::Inverse, Some(scale), stack)
    }

    /// Execute an unnormalized in-place N-D complex FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_with(
        &self,
        data: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.process_with_stack(data, direction, stack)
    }

    /// Execute an in-place forward N-D complex FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn forward_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(data, Direction::Forward, workspace)
    }

    /// Execute an unnormalized in-place inverse N-D complex FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(data, Direction::Inverse, workspace)
    }

    /// Execute a normalized in-place inverse N-D complex FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_normalized_with(
        &self,
        data: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.inverse_normalized_with_stack(data, stack)
    }

    /// Execute an unnormalized in-place N-D complex FFT (allocating temporary scratch).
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

    /// Execute an in-place forward N-D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn forward_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Forward)
    }

    /// Execute an unnormalized in-place inverse N-D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        self.process_in_place(data, Direction::Inverse)
    }

    /// Execute a normalized in-place inverse N-D complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn inverse_normalized_in_place(&self, data: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_normalized_with_stack(data, MemStack::new(&mut mem))
    }

    /// Out-of-place allocating forward N-D complex FFT.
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

    /// Out-of-place allocating unnormalized inverse N-D complex FFT.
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

    /// Out-of-place allocating normalized inverse N-D complex FFT.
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

/// Precomputed arbitrary-rank N-dimensional real-to-complex / complex-to-real FFT plan.
///
/// The last axis `d_{R-1}` is compressed to `d_{R-1} / 2 + 1` Hermitian bins in frequency
/// space (matching `numpy.fft.rfftn` / `irfftn`, [`crate::RfftPlan2D`], and [`crate::RfftPlan3D`]).
///
/// ```rust
/// use furrier_core::{Complex64, FftWorkspace, RfftPlanNd};
///
/// let plan = RfftPlanNd::<f64>::new(&[2, 3, 4, 6]).unwrap();
/// let mut ws = FftWorkspace::new();
/// let input: Vec<f64> = (0..plan.input_len()).map(|i| (i as f64 * 0.2).sin()).collect();
/// let mut spec = vec![Complex64::new(0.0, 0.0); plan.spectrum_len()];
/// let mut back = vec![0.0_f64; plan.input_len()];
/// plan.forward_with(&input, &mut spec, &mut ws).unwrap();
/// plan.inverse_normalized_with(&spec, &mut back, &mut ws).unwrap();
/// assert!((back[5] - input[5]).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct RfftPlanNd<F: Float> {
    shape: Vec<usize>,
    spectrum_shape: Vec<usize>,
    input_len: usize,
    spectrum_len: usize,
    last_rfft: RfftPlan<F>,
    outer_plans: Vec<FftPlan<F>>,
}

impl<F: Float> RfftPlanNd<F> {
    /// Construct an N-dimensional real FFT plan for row-major real tensors of dimensions `shape`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count overflows `usize`.
    pub fn new(shape: &[usize]) -> Result<Self, FftError> {
        let input_len = checked_shape_len(shape)?;
        let rank = shape.len();

        let last_dim = shape[rank - 1];
        let last_rfft = RfftPlan::new(last_dim)?;

        let mut spectrum_shape = shape.to_vec();
        spectrum_shape[rank - 1] = last_rfft.spectrum_len();
        let spectrum_len = checked_shape_len(&spectrum_shape)?;

        let mut outer_plans = Vec::with_capacity(rank - 1);
        for &dim in &shape[..rank - 1] {
            outer_plans.push(FftPlan::new(dim)?);
        }

        Ok(Self {
            shape: shape.to_vec(),
            spectrum_shape,
            input_len,
            spectrum_len,
            last_rfft,
            outer_plans,
        })
    }

    /// Construct an N-dimensional real FFT plan consulting a host-calibrated [`crate::FftWisdom`]
    /// table (works in `no_std + alloc`).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension, or
    /// [`FftError::SizeOverflow`] if the element count overflows `usize`.
    pub fn with_wisdom(shape: &[usize], wisdom: &crate::FftWisdom) -> Result<Self, FftError> {
        let input_len = checked_shape_len(shape)?;
        let rank = shape.len();

        let last_dim = shape[rank - 1];
        let last_rfft = RfftPlan::with_wisdom(last_dim, wisdom)?;

        let mut spectrum_shape = shape.to_vec();
        spectrum_shape[rank - 1] = last_rfft.spectrum_len();
        let spectrum_len = checked_shape_len(&spectrum_shape)?;

        let mut outer_plans = Vec::with_capacity(rank - 1);
        for &dim in &shape[..rank - 1] {
            outer_plans.push(FftPlan::with_wisdom(dim, wisdom)?);
        }

        Ok(Self {
            shape: shape.to_vec(),
            spectrum_shape,
            input_len,
            spectrum_len,
            last_rfft,
            outer_plans,
        })
    }

    /// Real-domain tensor dimensions `[d_0, ..., d_{R-1}]`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Half-spectrum tensor dimensions `[d_0, ..., d_{R-1} / 2 + 1]`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> &[usize] {
        &self.spectrum_shape
    }

    /// Tensor rank `shape().len()`.
    #[must_use]
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Total real input/output element count `prod(shape)` (alias for [`Self::input_len`]).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.input_len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.input_len == 0
    }

    /// Total real input/output element count `prod(shape)`.
    #[must_use]
    #[inline]
    pub fn input_len(&self) -> usize {
        self.input_len
    }

    /// Total half-spectrum complex element count `prod(spectrum_shape)`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.spectrum_len
    }

    /// Internal last-axis real FFT plan accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn last_rfft(&self) -> &RfftPlan<F> {
        &self.last_rfft
    }

    /// Internal outer-axes complex FFT plans accessor for `furrier-parallel`.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn outer_plans(&self) -> &[FftPlan<F>] {
        &self.outer_plans
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.shape.len() + self.spectrum_shape.len()) * size_of::<usize>()
            + self.last_rfft.estimated_bytes()
            + self
                .outer_plans
                .iter()
                .map(FftPlan::estimated_bytes)
                .sum::<usize>()
    }

    fn outer_axes_scratch_req(&self) -> StackReq {
        let mut req = StackReq::EMPTY;

        for (ax, plan) in self.outer_plans.iter().enumerate() {
            let dim = self.spectrum_shape[ax];
            let inner: usize = self.spectrum_shape[ax + 1..].iter().product();
            req = req.or(axis_scratch_req(plan, dim, inner));
        }

        req
    }

    /// Scratch memory required by [`Self::forward_with_stack`].
    #[must_use]
    pub fn forward_scratch_req(&self) -> StackReq {
        self.last_rfft
            .forward_scratch_req()
            .or(self.outer_axes_scratch_req())
    }

    /// Scratch memory required by [`Self::inverse_with_stack`] and [`Self::inverse_normalized_with_stack`].
    #[must_use]
    pub fn inverse_scratch_req(&self) -> StackReq {
        if self.outer_plans.is_empty() {
            return self.last_rfft.inverse_scratch_req();
        }

        let sub = self
            .outer_axes_scratch_req()
            .or(self.last_rfft.inverse_scratch_req());

        StackReq::new::<Complex<F>>(self.spectrum_len).and(sub)
    }

    /// Forward N-D real-to-complex FFT using caller scratch `stack`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.spectrum_len()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::forward_scratch_req`].
    pub fn forward_with_stack(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            });
        }

        if output.len() != self.spectrum_len {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.forward_scratch_req())?;

        let last_in = self.last_rfft.len();
        let last_out = self.last_rfft.spectrum_len();

        for (in_row, out_row) in input
            .chunks_exact(last_in)
            .zip(output.chunks_exact_mut(last_out))
        {
            self.last_rfft.forward_with_stack(in_row, out_row, stack)?;
        }

        for ax in (0..self.outer_plans.len()).rev() {
            let outer: usize = self.spectrum_shape[..ax].iter().product();
            let dim = self.spectrum_shape[ax];
            let inner: usize = self.spectrum_shape[ax + 1..].iter().product();

            transform_axis_in_place(
                &self.outer_plans[ax],
                output,
                AxisDims { outer, dim, inner },
                Direction::Forward,
                None,
                stack,
            );
        }

        Ok(())
    }

    fn inverse_impl(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        norm: Normalization,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if spectrum.len() != self.spectrum_len {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len,
                actual: spectrum.len(),
            });
        }

        if output.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.inverse_scratch_req())?;

        if self.outer_plans.is_empty() {
            return match norm {
                Normalization::Unnormalized => {
                    self.last_rfft.inverse_with_stack(spectrum, output, stack)
                }
                Normalization::Normalized => self
                    .last_rfft
                    .inverse_normalized_with_stack(spectrum, output, stack),
                Normalization::Ortho => {
                    self.last_rfft.inverse_with_stack(spectrum, output, stack)?;
                    if let Some(s) = norm.scale_factor(Direction::Inverse, self.input_len) {
                        let sf = F::from_f64(s);
                        for v in output.iter_mut() {
                            *v *= sf;
                        }
                    }
                    Ok(())
                }
            };
        }

        let (mut work, rest) = stack.make_with(self.spectrum_len, |i| spectrum[i]);

        for ax in (0..self.outer_plans.len()).rev() {
            let outer: usize = self.spectrum_shape[..ax].iter().product();
            let dim = self.spectrum_shape[ax];
            let inner: usize = self.spectrum_shape[ax + 1..].iter().product();

            transform_axis_in_place(
                &self.outer_plans[ax],
                &mut work,
                AxisDims { outer, dim, inner },
                Direction::Inverse,
                None,
                rest,
            );
        }

        let last_in = self.last_rfft.spectrum_len();
        let last_out = self.last_rfft.len();
        let scale = norm
            .scale_factor(Direction::Inverse, self.input_len)
            .map(F::from_f64);

        for (spec_row, out_row) in work
            .chunks_exact(last_in)
            .zip(output.chunks_exact_mut(last_out))
        {
            self.last_rfft.inverse_with_stack(spec_row, out_row, rest)?;
            if let Some(s) = scale {
                for v in out_row.iter_mut() {
                    *v *= s;
                }
            }
        }

        Ok(())
    }

    /// Unnormalized inverse N-D complex-to-real FFT using caller scratch `stack`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.input_len()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.inverse_impl(spectrum, output, Normalization::Unnormalized, stack)
    }

    /// Normalized (`1 / input_len`) inverse N-D complex-to-real FFT using caller scratch `stack`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.input_len()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.inverse_impl(spectrum, output, Normalization::Normalized, stack)
    }

    /// Forward N-D real-to-complex FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()` or
    /// `output.len() != self.spectrum_len()`.
    pub fn forward_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.forward_scratch_req());
        self.forward_with_stack(input, output, stack)
    }

    /// Unnormalized inverse N-D complex-to-real FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.input_len()`.
    pub fn inverse_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.inverse_scratch_req());
        self.inverse_with_stack(spectrum, output, stack)
    }

    /// Normalized inverse N-D complex-to-real FFT reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.input_len()`.
    pub fn inverse_normalized_with(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = workspace.stack_for(self.inverse_scratch_req());
        self.inverse_normalized_with_stack(spectrum, output, stack)
    }

    /// Allocating forward N-D real-to-complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.input_len()`.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.input_len {
            return Err(FftError::LengthMismatch {
                expected: self.input_len,
                actual: input.len(),
            });
        }

        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len];
        let mut mem = alloc_scratch_buffer(self.forward_scratch_req());
        self.forward_with_stack(input, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Allocating unnormalized inverse N-D complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()`.
    pub fn inverse(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len,
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.input_len];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Allocating normalized inverse N-D complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()`.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len,
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.input_len];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_normalized_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }
}
