//! Arbitrary-rank N-dimensional Discrete Cosine and Sine Transform plans (`DctPlanNd`, `DstPlanNd`).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::plan2d::padded_trans_stride;
use crate::workspace::alloc_scratch_buffer;
use crate::{FftError, FftWorkspace};

use super::{DctNorm, DctPlan, DctType, DstPlan, DstType};

/// Adjacent fiber block width for cache-friendly strided real N-D DCT/DST axis passes.
const ND_AXIS_BLOCK: usize = 8;

/// Compute the checked product of a non-empty dimension slice, rejecting zeros and overflow.
fn checked_nd_shape_len(shape: &[usize]) -> Result<usize, FftError> {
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

/// Validate and order transformed axes from innermost (largest index) to outermost.
fn validate_and_order_axes(shape: &[usize], axes: &[usize]) -> Result<Vec<usize>, FftError> {
    let rank = shape.len();
    let mut seen = vec![false; rank];

    for &ax in axes {
        if ax >= rank {
            return Err(FftError::InvalidParameter {
                message: format!("DCT/DST axis {ax} is out of bounds for rank {rank}"),
            });
        }

        if seen[ax] {
            return Err(FftError::InvalidParameter {
                message: format!("duplicate DCT/DST axis {ax}"),
            });
        }

        seen[ax] = true;
    }

    let mut ordered = axes.to_vec();
    ordered.sort_unstable_by(|a, b| b.cmp(a));

    Ok(ordered)
}

/// Scratch requirement for an in-place real 1D transform along an axis with `(dim, inner)`.
fn real_axis_scratch_req<F: Float>(inner_plan_req: StackReq, dim: usize, inner: usize) -> StackReq {
    if inner <= 1 {
        return inner_plan_req;
    }

    let block = ND_AXIS_BLOCK.min(inner);
    let stride = padded_trans_stride(dim);

    StackReq::new::<F>(block * stride).and(inner_plan_req)
}

/// Apply an in-place 1D real transform across all fibers of a single axis `(dim, inner)`.
fn transform_real_axis_in_place<F: Float, P>(
    data: &mut [F],
    dim: usize,
    inner: usize,
    stack: &mut MemStack,
    mut run_1d: P,
) where
    P: FnMut(&mut [F], &mut MemStack),
{
    if inner == 1 {
        for chunk in data.chunks_exact_mut(dim) {
            run_1d(chunk, stack);
        }

        return;
    }

    let block = ND_AXIS_BLOCK.min(inner);
    let stride = padded_trans_stride(dim);
    let (fibers, rest) = stack.make_uninit::<F>(block * stride);
    let slab = dim * inner;

    for slab_slice in data.chunks_exact_mut(slab) {
        let mut b_start = 0usize;

        while b_start < inner {
            let cols = block.min(inner - b_start);

            for d in 0..dim {
                let row_base = d * inner + b_start;
                for c in 0..cols {
                    fibers[c * stride + d].write(slab_slice[row_base + c]);
                }
            }

            for c in 0..cols {
                // SAFETY: `fibers[c * stride .. c * stride + dim]` was initialized above.
                let fiber =
                    unsafe { assume_init_slice_mut(&mut fibers[c * stride..c * stride + dim]) };
                run_1d(fiber, rest);
            }

            for d in 0..dim {
                let row_base = d * inner + b_start;
                for c in 0..cols {
                    // SAFETY: `fibers[c * stride + d]` remains initialized after `run_1d`.
                    slab_slice[row_base + c] = unsafe { fibers[c * stride + d].assume_init_read() };
                }
            }

            b_start += cols;
        }
    }
}

/// Precomputed arbitrary-rank N-dimensional Discrete Cosine Transform plan (DCT I–IV)
/// over row-major real arrays, with optional axis-selective execution.
///
/// ```rust
/// use furrier_core::{DctNorm, DctPlanNd, DctType, FftWorkspace};
///
/// let fwd = DctPlanNd::<f64>::new(&[2, 3, 4], DctType::Type2, DctNorm::Ortho).unwrap();
/// let inv = DctPlanNd::<f64>::new(&[2, 3, 4], DctType::Type3, DctNorm::Ortho).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let input: Vec<f64> = (0..fwd.len()).map(|i| ((i as f64) * 0.37).sin()).collect();
/// let mut freq = vec![0.0_f64; fwd.len()];
/// let mut back = vec![0.0_f64; fwd.len()];
///
/// fwd.process_with(&input, &mut freq, &mut ws).unwrap();
/// inv.process_with(&freq, &mut back, &mut ws).unwrap();
/// assert!((back[7] - input[7]).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct DctPlanNd<F: Float> {
    shape: Vec<usize>,
    axes: Vec<usize>,
    dct_type: DctType,
    norm: DctNorm,
    total_len: usize,
    axis_plans: Vec<DctPlan<F>>,
}

impl<F: Float> DctPlanNd<F> {
    /// Construct a full N-dimensional DCT plan transforming every axis of `shape`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and any axis has length `< 2`.
    /// - [`FftError::SizeOverflow`] if the element count or scratch stride overflows `usize`.
    pub fn new(shape: &[usize], dct_type: DctType, norm: DctNorm) -> Result<Self, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        Self::new_axes(shape, &axes, dct_type, norm)
    }

    /// Construct an axis-selective N-dimensional DCT plan transforming only `axes` of `shape`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and any transformed axis has length `< 2`.
    /// - [`FftError::InvalidParameter`] if any axis is out of bounds or duplicated.
    /// - [`FftError::SizeOverflow`] if the element count or scratch stride overflows `usize`.
    pub fn new_axes(
        shape: &[usize],
        axes: &[usize],
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, FftError> {
        let total_len = checked_nd_shape_len(shape)?;
        let ordered_axes = validate_and_order_axes(shape, axes)?;

        let mut axis_plans = Vec::with_capacity(ordered_axes.len());

        for &ax in &ordered_axes {
            let dim = shape[ax];
            let inner: usize = shape[ax + 1..].iter().product();

            if inner > 1 {
                ND_AXIS_BLOCK
                    .min(inner)
                    .checked_mul(padded_trans_stride(dim))
                    .ok_or(FftError::SizeOverflow)?;
            }

            axis_plans.push(DctPlan::new(dim, dct_type, norm)?);
        }

        Ok(Self {
            shape: shape.to_vec(),
            axes: ordered_axes,
            dct_type,
            norm,
            total_len,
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

    /// Total element count `prod(shape)`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.total_len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    /// DCT variant (`Type1`..`Type4`).
    #[must_use]
    #[inline]
    pub fn dct_type(&self) -> DctType {
        self.dct_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.norm
    }

    /// Whether orthonormal scaling is enabled.
    #[must_use]
    #[inline]
    pub fn is_ortho(&self) -> bool {
        self.norm == DctNorm::Ortho
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.shape.len() + self.axes.len()) * size_of::<usize>()
            + self
                .axis_plans
                .iter()
                .map(DctPlan::estimated_bytes)
                .sum::<usize>()
    }

    /// Scratch requirement for [`Self::process_with_stack`] and [`Self::process_in_place_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let mut req = StackReq::EMPTY;

        for (&ax, plan) in self.axes.iter().zip(self.axis_plans.iter()) {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();
            req = req.or(real_axis_scratch_req::<F>(
                plan.in_place_scratch_req(),
                dim,
                inner,
            ));
        }

        req
    }

    /// Execute the N-D DCT from `input` into `output` using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        input: &[F],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: input.len(),
            });
        }

        if output.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        if self.axes.is_empty() {
            output.copy_from_slice(input);
            return Ok(());
        }

        let start_idx = if self.axes[0] == self.shape.len() - 1 {
            let dim = self.shape[self.axes[0]];
            let plan0 = &self.axis_plans[0];

            for (in_row, out_row) in input.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
                plan0.process_unchecked(in_row, out_row, stack);
            }

            1usize
        } else {
            output.copy_from_slice(input);
            0usize
        };

        for (&ax, plan) in self.axes[start_idx..]
            .iter()
            .zip(self.axis_plans[start_idx..].iter())
        {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();

            transform_real_axis_in_place(output, dim, inner, stack, |fiber, s| {
                plan.process_in_place_with_stack(fiber, s)
                    .expect("validated N-D DCT scratch");
            });
        }

        Ok(())
    }

    /// Execute the N-D DCT in place on `data` using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_in_place_with_stack(
        &self,
        data: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if data.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        for (&ax, plan) in self.axes.iter().zip(self.axis_plans.iter()) {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();

            transform_real_axis_in_place(data, dim, inner, stack, |fiber, s| {
                plan.process_in_place_with_stack(fiber, s)
                    .expect("validated N-D DCT scratch");
            });
        }

        Ok(())
    }

    /// Execute the N-D DCT from `input` into `output` reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(input, output, workspace.stack_for(self.scratch_req()))
    }

    /// Execute the N-D DCT in place on `data` reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn process_in_place_with(
        &self,
        data: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_in_place_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating N-D DCT returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.total_len];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Convenience allocating in-place N-D DCT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(&self, data: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_in_place_with_stack(data, MemStack::new(&mut mem))
    }
}

/// Precomputed arbitrary-rank N-dimensional Discrete Sine Transform plan (DST I–IV)
/// over row-major real arrays, with optional axis-selective execution.
///
/// ```rust
/// use furrier_core::{DctNorm, DstPlanNd, DstType, FftWorkspace};
///
/// let plan = DstPlanNd::<f64>::new(&[2, 3, 4], DstType::Type1, DctNorm::Ortho).unwrap();
/// let mut ws = FftWorkspace::new();
///
/// let input: Vec<f64> = (0..plan.len()).map(|i| ((i as f64) * 0.41).cos()).collect();
/// let mut data = input.clone();
///
/// // Orthonormal DST-I is self-inverse along every axis.
/// plan.process_in_place_with(&mut data, &mut ws).unwrap();
/// plan.process_in_place_with(&mut data, &mut ws).unwrap();
/// assert!((data[5] - input[5]).abs() < 1e-12);
/// ```
#[derive(Clone, Debug)]
pub struct DstPlanNd<F: Float> {
    shape: Vec<usize>,
    axes: Vec<usize>,
    dst_type: DstType,
    norm: DctNorm,
    total_len: usize,
    axis_plans: Vec<DstPlan<F>>,
}

impl<F: Float> DstPlanNd<F> {
    /// Construct a full N-dimensional DST plan transforming every axis of `shape`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::SizeOverflow`] if the element count or scratch stride overflows `usize`.
    pub fn new(shape: &[usize], dst_type: DstType, norm: DctNorm) -> Result<Self, FftError> {
        let axes: Vec<usize> = (0..shape.len()).collect();
        Self::new_axes(shape, &axes, dst_type, norm)
    }

    /// Construct an axis-selective N-dimensional DST plan transforming only `axes` of `shape`.
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroLength`] if `shape` is empty or contains a zero dimension.
    /// - [`FftError::InvalidParameter`] if any axis is out of bounds or duplicated.
    /// - [`FftError::SizeOverflow`] if the element count or scratch stride overflows `usize`.
    pub fn new_axes(
        shape: &[usize],
        axes: &[usize],
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, FftError> {
        let total_len = checked_nd_shape_len(shape)?;
        let ordered_axes = validate_and_order_axes(shape, axes)?;

        let mut axis_plans = Vec::with_capacity(ordered_axes.len());

        for &ax in &ordered_axes {
            let dim = shape[ax];
            let inner: usize = shape[ax + 1..].iter().product();

            if inner > 1 {
                ND_AXIS_BLOCK
                    .min(inner)
                    .checked_mul(padded_trans_stride(dim))
                    .ok_or(FftError::SizeOverflow)?;
            }

            axis_plans.push(DstPlan::new(dim, dst_type, norm)?);
        }

        Ok(Self {
            shape: shape.to_vec(),
            axes: ordered_axes,
            dst_type,
            norm,
            total_len,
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

    /// Total element count `prod(shape)`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.total_len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    /// DST variant (`Type1`..`Type4`).
    #[must_use]
    #[inline]
    pub fn dst_type(&self) -> DstType {
        self.dst_type
    }

    /// Normalization convention ([`DctNorm::Unnormalized`] or [`DctNorm::Ortho`]).
    #[must_use]
    #[inline]
    pub fn norm(&self) -> DctNorm {
        self.norm
    }

    /// Whether orthonormal scaling is enabled.
    #[must_use]
    #[inline]
    pub fn is_ortho(&self) -> bool {
        self.norm == DctNorm::Ortho
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        size_of::<Self>()
            + (self.shape.len() + self.axes.len()) * size_of::<usize>()
            + self
                .axis_plans
                .iter()
                .map(DstPlan::estimated_bytes)
                .sum::<usize>()
    }

    /// Scratch requirement for [`Self::process_with_stack`] and [`Self::process_in_place_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let mut req = StackReq::EMPTY;

        for (&ax, plan) in self.axes.iter().zip(self.axis_plans.iter()) {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();
            req = req.or(real_axis_scratch_req::<F>(
                plan.in_place_scratch_req(),
                dim,
                inner,
            ));
        }

        req
    }

    /// Execute the N-D DST from `input` into `output` using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        input: &[F],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: input.len(),
            });
        }

        if output.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        if self.axes.is_empty() {
            output.copy_from_slice(input);
            return Ok(());
        }

        let start_idx = if self.axes[0] == self.shape.len() - 1 {
            let dim = self.shape[self.axes[0]];
            let plan0 = &self.axis_plans[0];

            for (in_row, out_row) in input.chunks_exact(dim).zip(output.chunks_exact_mut(dim)) {
                plan0.process_unchecked(in_row, out_row, stack);
            }

            1usize
        } else {
            output.copy_from_slice(input);
            0usize
        };

        for (&ax, plan) in self.axes[start_idx..]
            .iter()
            .zip(self.axis_plans[start_idx..].iter())
        {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();

            transform_real_axis_in_place(output, dim, inner, stack, |fiber, s| {
                plan.process_in_place_with_stack(fiber, s)
                    .expect("validated N-D DST scratch");
            });
        }

        Ok(())
    }

    /// Execute the N-D DST in place on `data` using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_in_place_with_stack(
        &self,
        data: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if data.len() != self.total_len {
            return Err(FftError::LengthMismatch {
                expected: self.total_len,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        for (&ax, plan) in self.axes.iter().zip(self.axis_plans.iter()) {
            let dim = self.shape[ax];
            let inner: usize = self.shape[ax + 1..].iter().product();

            transform_real_axis_in_place(data, dim, inner, stack, |fiber, s| {
                plan.process_in_place_with_stack(fiber, s)
                    .expect("validated N-D DST scratch");
            });
        }

        Ok(())
    }

    /// Execute the N-D DST from `input` into `output` reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        input: &[F],
        output: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(input, output, workspace.stack_for(self.scratch_req()))
    }

    /// Execute the N-D DST in place on `data` reusing a growable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    #[inline]
    pub fn process_in_place_with(
        &self,
        data: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_in_place_with_stack(data, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience allocating N-D DST returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.total_len];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Convenience allocating in-place N-D DST.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(&self, data: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_in_place_with_stack(data, MemStack::new(&mut mem))
    }
}
