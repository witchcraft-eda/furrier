use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::{self, as_uninit_slice_mut, assume_init_slice_mut};
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftWorkspace};

use super::cache::{
    check_stack, dif_padded_stride_real, four_step_split_panel_width, padded_real_stride,
    vertical_s_stride,
};
use super::factor::split_plane_len;
use super::runners::{
    run_bluestein_in_place, run_bluestein_out_of_place, run_dif_split_in_place,
    run_dif_split_out_of_place, run_dif_split_rfft_forward_even, run_dif_split_split_in_place,
    run_four_step_aos, run_four_step_split_in_place, run_rader_in_place, run_rader_out_of_place,
    run_stockham_from_scratch_to_output, run_stockham_in_place, run_stockham_out_of_place,
    run_stockham_split_in_place, run_vertical_four_step_aos_in_place,
    run_vertical_four_step_aos_out_of_place, run_vertical_four_step_split_in_place,
};
use super::{FftPlan, PlanKind};

impl<F: Float> FftPlan<F> {
    /// Execute without re-checking buffer length or stack capacity (internal hot path).
    #[inline]
    pub(crate) fn process_unchecked(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) {
        self.process_scaled_unchecked(buffer, direction, None, stack);
    }

    /// Execute with optional fused output scaling (`scale = Some(1/N)` for normalized inverse).
    #[inline]
    pub(crate) fn process_scaled_unchecked(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        let inverse = direction == Direction::Inverse;

        match &self.kind {
            PlanKind::Trivial => {}
            PlanKind::Fixed2 => kernels::codelets::fft_2(buffer),
            PlanKind::Fixed3 => kernels::codelets::fft_3(buffer, inverse),
            PlanKind::Fixed4 => kernels::codelets::fft_4(buffer, inverse),
            PlanKind::Fixed5 => kernels::codelets::fft_5(buffer, inverse),
            PlanKind::Fixed7 => kernels::codelets::fft_7(buffer, inverse),
            PlanKind::Fixed8 => kernels::codelets::fft_8(buffer, inverse),
            PlanKind::Fixed16 => kernels::codelets::fft_16(buffer, inverse),
            PlanKind::Fixed32 { twiddles } => kernels::codelets::fft_32(buffer, twiddles, inverse),
            PlanKind::Fixed64 { twiddles } => kernels::codelets::fft_64(buffer, twiddles, inverse),
            PlanKind::Fixed128 { twiddles } => {
                kernels::codelets::fft_128(buffer, twiddles, inverse)
            }
            PlanKind::GeneratedCodelet => {
                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                {
                    let handled = match buffer.len() {
                        9 => kernels::avx512_aos::try_fft_9(buffer, inverse),
                        12 => kernels::avx512_aos::try_fft_12(buffer, inverse),
                        15 => kernels::avx512_aos::try_fft_15(buffer, inverse),
                        _ => false,
                    };

                    if handled {
                        if let Some(s) = scale {
                            kernels::scale_slice(buffer, s);
                        }

                        return;
                    }
                }

                kernels::generated::exec_generated_aos(buffer, inverse);
            }
            PlanKind::VerticalFourStep(v) => {
                run_vertical_four_step_aos_in_place(v, buffer, inverse, scale, stack);
                return;
            }
            PlanKind::Stockham(stages) => {
                let (scratch, _) = stack.make_uninit::<Complex<F>>(self.len);
                run_stockham_in_place(stages, buffer, scratch, inverse);
            }
            PlanKind::DifSplit(d) => {
                run_dif_split_in_place(d, buffer, direction, scale, stack);
                return;
            }
            PlanKind::FourStep(fs) => {
                run_four_step_aos(fs, None, buffer, direction, scale, stack);
                return;
            }
            PlanKind::Rader(r) => {
                run_rader_in_place(r, buffer, inverse, stack);
            }
            PlanKind::Bluestein(b) => {
                run_bluestein_in_place(b, buffer, inverse, stack);
            }
        }

        if let Some(s) = scale {
            kernels::scale_slice(buffer, s);
        }
    }

    /// Execute an in-place forward or inverse transform using caller-owned scratch.
    ///
    /// Performs zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if buffer.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buffer.len(),
            });
        }

        let req = self.scratch_req();
        check_stack(stack, req)?;

        self.process_unchecked(buffer, direction, stack);
        Ok(())
    }

    /// Execute an in-place forward transform using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn forward_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buffer, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse transform using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    #[inline]
    pub fn inverse_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buffer, Direction::Inverse, stack)
    }

    /// Execute an in-place inverse transform scaled by `1 / N` using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if buffer.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let scale = F::from_f64(1.0 / (self.len as f64));
        self.process_scaled_unchecked(buffer, Direction::Inverse, Some(scale), stack);
        Ok(())
    }

    /// Scratch requirement for [`Self::process_strided_with_stack`] when `elem_stride > 1`.
    #[must_use]
    #[inline]
    pub fn strided_scratch_req(&self) -> StackReq {
        StackReq::new::<Complex<F>>(self.len).and(self.scratch_req())
    }

    /// Execute an in-place transform across `batch` contiguous length-`N` slices using one stack.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy
    /// [`Self::scratch_req`].
    pub fn process_batch_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if !buffer.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let batch = buffer.len() / self.len;
        if kernels::sme2::try_fft_batch_strided(
            buffer,
            self.len,
            self.len,
            batch,
            direction == Direction::Inverse,
            None,
        ) {
            return Ok(());
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let start = kernels::avx512_aos::try_fft_odd_batch(
            buffer,
            self.len,
            batch,
            direction == Direction::Inverse,
            None,
        );

        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let start = 0usize;

        for chunk in buffer[start * self.len..].chunks_exact_mut(self.len) {
            self.process_unchecked(chunk, direction, stack);
        }

        Ok(())
    }

    /// Execute normalized (`1 / N`) in-place inverse transforms across `batch` contiguous
    /// length-`N` slices using one stack.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy
    /// [`Self::scratch_req`].
    pub fn inverse_normalized_batch_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if !buffer.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let scale = F::from_f64(1.0 / (self.len as f64));
        let batch = buffer.len() / self.len;

        if kernels::sme2::try_fft_batch_strided(
            buffer,
            self.len,
            self.len,
            batch,
            true,
            Some(scale),
        ) {
            return Ok(());
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let start =
            kernels::avx512_aos::try_fft_odd_batch(buffer, self.len, batch, true, Some(scale));

        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        let start = 0usize;

        for chunk in buffer[start * self.len..].chunks_exact_mut(self.len) {
            self.process_scaled_unchecked(chunk, Direction::Inverse, Some(scale), stack);
        }

        Ok(())
    }

    /// Execute an in-place transform across `batch` strided slices within `buffer`.
    ///
    /// Transform `b` (`0 <= b < batch`) reads and writes elements at indices
    /// `b * batch_stride + k * elem_stride` for `0 <= k < self.len()`.
    ///
    /// When `elem_stride == 1`, each slice is transformed directly in place without
    /// gathering (requiring only [`Self::scratch_req`]); when `elem_stride > 1`, each
    /// slice is gathered into `stack`, transformed, and scattered back (requiring
    /// [`Self::strided_scratch_req`]).
    ///
    /// # Errors
    ///
    /// - [`FftError::ZeroStride`] if `elem_stride == 0`.
    /// - [`FftError::SizeOverflow`] if the strided buffer span overflows `usize`.
    /// - [`FftError::LengthMismatch`] if `buffer.len()` is smaller than the minimum required span.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`]
    ///   (for `elem_stride == 1`) or [`Self::strided_scratch_req`] (for `elem_stride > 1`).
    pub fn process_strided_with_stack(
        &self,
        buffer: &mut [Complex<F>],
        elem_stride: usize,
        batch: usize,
        batch_stride: usize,
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if elem_stride == 0 {
            return Err(FftError::ZeroStride);
        }

        if batch == 0 {
            return Ok(());
        }

        let max_batch_off = (batch - 1)
            .checked_mul(batch_stride)
            .ok_or(FftError::SizeOverflow)?;
        let max_elem_off = (self.len - 1)
            .checked_mul(elem_stride)
            .ok_or(FftError::SizeOverflow)?;
        let min_len = max_batch_off
            .checked_add(max_elem_off)
            .and_then(|v| v.checked_add(1))
            .ok_or(FftError::SizeOverflow)?;

        if buffer.len() < min_len {
            return Err(FftError::LengthMismatch {
                expected: min_len,
                actual: buffer.len(),
            });
        }

        if elem_stride == 1 {
            check_stack(stack, self.scratch_req())?;

            for b in 0..batch {
                let off = b * batch_stride;
                self.process_unchecked(&mut buffer[off..off + self.len], direction, stack);
            }

            return Ok(());
        }

        check_stack(stack, self.strided_scratch_req())?;

        let (line_uninit, rest) = stack.make_uninit::<Complex<F>>(self.len);

        for b in 0..batch {
            let off = b * batch_stride;
            for (k, dst) in line_uninit.iter_mut().enumerate() {
                dst.write(buffer[off + k * elem_stride]);
            }

            // SAFETY: all `self.len` entries of `line_uninit` were written above.
            let line = unsafe { assume_init_slice_mut(line_uninit) };
            self.process_unchecked(line, direction, rest);

            for (k, &val) in line.iter().enumerate() {
                buffer[off + k * elem_stride] = val;
            }
        }

        Ok(())
    }

    /// Execute an in-place transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn process_with(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with_stack(buffer, direction, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an in-place forward transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn forward_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an unnormalized in-place inverse transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn inverse_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Execute a `1 / N`-scaled in-place inverse transform using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Execute an in-place transform across `batch` contiguous length-`N` slices using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`.
    #[inline]
    pub fn process_batch_with(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_batch_with_stack(buffer, direction, workspace.stack_for(self.scratch_req()))
    }

    /// Execute normalized (`1 / N`) in-place inverse transforms across `batch` contiguous
    /// length-`N` slices using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `buffer.len()` is not a multiple of
    /// `self.len()`.
    #[inline]
    pub fn inverse_normalized_batch_with(
        &self,
        buffer: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_batch_with_stack(buffer, workspace.stack_for(self.scratch_req()))
    }

    /// Convenience in-place transform in `direction` (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn process_in_place(
        &self,
        buffer: &mut [Complex<F>],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(buffer, direction, MemStack::new(&mut mem))
    }

    /// Convenience allocating forward transform returning a new `Vec<Complex<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.forward_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating unnormalized inverse transform returning a new `Vec<Complex<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience allocating `1 / N`-scaled inverse transform returning a new `Vec<Complex<F>>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(&self, input: &[Complex<F>]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = input.to_vec();
        self.inverse_normalized_in_place(&mut out)?;
        Ok(out)
    }

    /// Convenience in-place forward transform (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn forward_in_place(&self, buffer: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.forward_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Convenience unnormalized in-place inverse transform (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn inverse_in_place(&self, buffer: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Convenience `1 / N`-scaled in-place inverse transform (allocates temporary scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn inverse_normalized_in_place(&self, buffer: &mut [Complex<F>]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.inverse_normalized_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Out-of-place forward transform from `input` into `output`.
    ///
    /// For Stockham, Rader, and Bluestein plans this reads `input` directly into
    /// stage 0 without an extra `output.copy_from_slice(input)` pass.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn forward_out_of_place(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_out_of_place_with_stack(input, output, Direction::Forward, stack)
    }

    /// Out-of-place unnormalized inverse transform from `input` into `output`.
    ///
    /// For Stockham, Rader, MixedFactor, and Bluestein plans this reads `input` directly
    /// without an extra `output.copy_from_slice(input)` pass.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn inverse_out_of_place(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_out_of_place_with_stack(input, output, Direction::Inverse, stack)
    }

    /// Out-of-place `1 / N`-scaled inverse transform from `input` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn inverse_normalized_out_of_place(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        if output.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;
        let scale = F::from_f64(1.0 / (self.len as f64));
        self.process_out_of_place_scaled_unchecked(
            input,
            output,
            Direction::Inverse,
            Some(scale),
            stack,
        );

        Ok(())
    }

    /// Out-of-place transform in `direction` from `input` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::scratch_req`].
    pub fn process_out_of_place_with_stack(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        if output.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;
        self.process_out_of_place_scaled_unchecked(input, output, direction, None, stack);
        Ok(())
    }

    /// Out-of-place transform without re-checking lengths or stack capacity (internal hot path).
    #[inline]
    pub(crate) fn process_out_of_place_unchecked(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        stack: &mut MemStack,
    ) {
        self.process_out_of_place_scaled_unchecked(input, output, direction, None, stack);
    }

    #[inline]
    fn process_out_of_place_scaled_unchecked(
        &self,
        input: &[Complex<F>],
        output: &mut [Complex<F>],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        let inverse = direction == Direction::Inverse;

        match &self.kind {
            PlanKind::VerticalFourStep(v) => {
                run_vertical_four_step_aos_out_of_place(v, input, output, inverse, scale, stack);
                return;
            }

            PlanKind::Stockham(stages) => {
                let (scratch, _) = stack.make_uninit::<Complex<F>>(self.len);
                run_stockham_out_of_place(stages, input, output, scratch, inverse);
            }

            PlanKind::DifSplit(d) => {
                run_dif_split_out_of_place(d, input, output, direction, scale, stack);
                return;
            }

            PlanKind::FourStep(fs) => {
                run_four_step_aos(fs, Some(input), output, direction, scale, stack);
                return;
            }

            PlanKind::Rader(r) => {
                run_rader_out_of_place(r, input, output, inverse, stack);
            }

            PlanKind::Bluestein(b) => {
                run_bluestein_out_of_place(b, input, output, inverse, stack);
            }

            _ => {
                output.copy_from_slice(input);
                self.process_scaled_unchecked(output, direction, scale, stack);
                return;
            }
        }

        if let Some(s) = scale {
            kernels::scale_slice(output, s);
        }
    }

    /// Even-length RFFT forward FFT + unpack directly into `output[0..=half]`.
    ///
    /// For `DifSplit` plans this fuses the final radix-interleave transpose with RFFT unpack,
    /// saving a full read+write pass over the output spectrum.
    #[inline]
    pub(crate) fn process_rfft_forward_even_unchecked(
        &self,
        packed_input: &[Complex<F>],
        twiddles_fwd: &[Complex<F>],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) {
        if let PlanKind::DifSplit(d) = &self.kind {
            run_dif_split_rfft_forward_even(d, packed_input, twiddles_fwd, output, stack);
            return;
        }

        self.process_out_of_place_unchecked(
            packed_input,
            &mut output[..self.len],
            Direction::Forward,
            stack,
        );
        kernels::rfft_unpack_even_in_place(output, twiddles_fwd);
    }

    /// Even-length IRFFT fused pack + inverse FFT directly into `output` with zero extra copies.
    ///
    /// For odd-stage Stockham plans, packing into `stack` first lets the ping-pong stages land
    /// directly in `output` without a trailing copy; for even-stage Stockham and all other plans,
    /// packing directly into `output` runs strictly in place using only `self.scratch_req()`.
    #[inline]
    pub(crate) fn process_rfft_inverse_even_unchecked(
        &self,
        spectrum: &[Complex<F>],
        twiddles_fwd: &[Complex<F>],
        output: &mut [Complex<F>],
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        if let PlanKind::Stockham(stages) = &self.kind
            && !stages.len().is_multiple_of(2)
        {
            let (scratch_uninit, _) = stack.make_uninit::<Complex<F>>(self.len);
            let scratch = kernels::rfft_pack_even(spectrum, twiddles_fwd, scratch_uninit, scale);
            run_stockham_from_scratch_to_output(stages, scratch, output, true);
            return;
        }

        // SAFETY: `rfft_pack_even` writes initialized `Complex<F>` values to all `self.len` slots.
        let out_uninit = unsafe { as_uninit_slice_mut(output) };
        let packed = kernels::rfft_pack_even(spectrum, twiddles_fwd, out_uninit, scale);
        self.process_unchecked(packed, Direction::Inverse, stack);
    }

    // ========================================================================
    // Split-Complex (SoA) 1D Execution API
    // ========================================================================

    /// Scratch memory requirement for zero-allocation split-complex (SoA) execution
    /// via [`Self::process_split_with_stack`] and friends.
    #[must_use]
    #[inline]
    pub fn split_scratch_req(&self) -> StackReq {
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::Fixed32 { .. }
            | PlanKind::Fixed64 { .. }
            | PlanKind::Fixed128 { .. }
            | PlanKind::GeneratedCodelet => StackReq::EMPTY,
            PlanKind::VerticalFourStep(v) => {
                let s_stride = vertical_s_stride::<F>(v.n2);
                let elems = v.n1 * s_stride;
                let plane = split_plane_len(elems);
                StackReq::new::<F>(plane).and(StackReq::new::<F>(elems))
            }
            PlanKind::Stockham(_) => {
                let plane = split_plane_len(self.len);
                StackReq::new::<F>(plane).and(StackReq::new::<F>(self.len))
            }
            PlanKind::DifSplit(d) => {
                let elems = d.radix * dif_padded_stride_real::<F>(d.m);
                let plane = split_plane_len(elems);
                StackReq::new::<F>(plane)
                    .and(StackReq::new::<F>(elems))
                    .and(d.sub.split_scratch_req())
            }
            PlanKind::FourStep(fs) => {
                let mid_elems = fs.n1 * padded_real_stride::<F>(fs.n2);
                let mid_plane = split_plane_len(mid_elems);
                let pan_elems =
                    four_step_split_panel_width::<F>(fs.n1, fs.n2) * padded_real_stride::<F>(fs.n1);
                let pan_plane = split_plane_len(pan_elems);
                StackReq::new::<F>(mid_plane)
                    .and(StackReq::new::<F>(mid_elems))
                    .and(StackReq::new::<F>(pan_plane))
                    .and(StackReq::new::<F>(pan_elems))
                    .and(StackReq::any_of(&[
                        fs.plan1.split_scratch_req(),
                        fs.plan2.split_scratch_req(),
                    ]))
            }
            PlanKind::Rader(_) | PlanKind::Bluestein(_) => {
                StackReq::new::<Complex<F>>(self.len).and(self.scratch_req())
            }
        }
    }

    /// Execute an in-place split-complex (SoA) transform without re-checking lengths or scratch.
    #[inline]
    pub(crate) fn process_split_scaled_unchecked(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
        scale: Option<F>,
        stack: &mut MemStack,
    ) {
        let inverse = direction == Direction::Inverse;

        match &self.kind {
            PlanKind::Trivial => {}
            PlanKind::Fixed2 => kernels::split::fft_2(re, im),
            PlanKind::Fixed3 => kernels::split::fft_3(re, im, inverse),
            PlanKind::Fixed4 => kernels::split::fft_4(re, im, inverse),
            PlanKind::Fixed5 => kernels::split::fft_5(re, im, inverse),
            PlanKind::Fixed7 => kernels::split::fft_7(re, im, inverse),
            PlanKind::Fixed8 => kernels::split::fft_8(re, im, inverse),
            PlanKind::Fixed16 => kernels::split::fft_16(re, im, inverse),
            PlanKind::Fixed32 { twiddles } => kernels::split::fft_32(re, im, twiddles, inverse),
            PlanKind::Fixed64 { twiddles } => kernels::split::fft_64(re, im, twiddles, inverse),
            PlanKind::Fixed128 { twiddles } => kernels::split::fft_128(re, im, twiddles, inverse),
            PlanKind::GeneratedCodelet => kernels::generated::exec_generated_soa(re, im, inverse),
            PlanKind::VerticalFourStep(v) => {
                run_vertical_four_step_split_in_place(v, re, im, inverse, scale, stack);
                return;
            }
            PlanKind::Stockham(stages) => {
                let plane = split_plane_len(self.len);
                let (scr_re_padded, rest) = stack.make_uninit::<F>(plane);
                let (scr_im, _) = rest.make_uninit::<F>(self.len);
                run_stockham_split_in_place(
                    stages,
                    re,
                    im,
                    &mut scr_re_padded[..self.len],
                    scr_im,
                    inverse,
                );
            }
            PlanKind::DifSplit(d) => {
                run_dif_split_split_in_place(d, re, im, direction, scale, stack);
                return;
            }
            PlanKind::FourStep(fs) => {
                run_four_step_split_in_place(fs, re, im, direction, scale, stack);
                return;
            }
            PlanKind::Rader(_) | PlanKind::Bluestein(_) => {
                let (buf_uninit, rest) = stack.make_uninit::<Complex<F>>(self.len);
                let buf = kernels::split::pack_split_to_complex(re, im, buf_uninit);
                self.process_scaled_unchecked(buf, direction, scale, rest);
                kernels::split::unpack_complex_to_split(buf, re, im);
                return;
            }
        }

        if let Some(s) = scale {
            kernels::split::scale_slice(re, im, s);
        }
    }

    /// Execute an in-place forward or inverse 1D FFT directly on separate real and imaginary
    /// slices (Structure-of-Arrays / split-complex layout) using caller-owned scratch.
    ///
    /// Performs zero heap allocations and runs native contiguous SIMD SoA kernels on
    /// fixed-size, Stockham, and DIF-split plans.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    pub fn process_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if re.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: re.len(),
            });
        }

        if im.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: im.len(),
            });
        }

        check_stack(stack, self.split_scratch_req())?;

        self.process_split_scaled_unchecked(re, im, direction, None, stack);
        Ok(())
    }

    /// Execute an in-place forward 1D FFT directly on split-complex `(re, im)` slices
    /// using caller-owned scratch (zero heap allocations).
    ///
    /// ```rust
    /// use furrier_core::{FftPlan, MemBuffer, MemStack};
    ///
    /// let plan = FftPlan::<f64>::new(256).unwrap();
    /// let mut re: Vec<f64> = (0..256).map(|i| (i as f64 * 0.1).sin()).collect();
    /// let mut im = vec![0.0_f64; 256];
    /// let orig_re = re.clone();
    ///
    /// let mut mem = MemBuffer::new(plan.split_scratch_req());
    /// let stack = MemStack::new(&mut mem);
    ///
    /// plan.forward_split_with_stack(&mut re, &mut im, stack).unwrap();
    /// plan.inverse_normalized_split_with_stack(&mut re, &mut im, stack).unwrap();
    ///
    /// for (a, b) in re.iter().zip(orig_re.iter()) {
    ///     assert!((a - b).abs() < 1e-12);
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    #[inline]
    pub fn forward_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_split_with_stack(re, im, Direction::Forward, stack)
    }

    /// Execute an unnormalized in-place inverse 1D FFT directly on split-complex `(re, im)`
    /// slices using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    #[inline]
    pub fn inverse_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_split_with_stack(re, im, Direction::Inverse, stack)
    }

    /// Execute an in-place inverse 1D FFT scaled by `1 / N` directly on split-complex
    /// `(re, im)` slices using caller-owned scratch.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::split_scratch_req`].
    pub fn inverse_normalized_split_with_stack(
        &self,
        re: &mut [F],
        im: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if re.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: re.len(),
            });
        }

        if im.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: im.len(),
            });
        }

        check_stack(stack, self.split_scratch_req())?;

        let scale = F::from_f64(1.0 / (self.len as f64));
        self.process_split_scaled_unchecked(re, im, Direction::Inverse, Some(scale), stack);
        Ok(())
    }

    /// Execute an in-place split-complex 1D FFT in `direction` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn process_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_split_with_stack(
            re,
            im,
            direction,
            workspace.stack_for(self.split_scratch_req()),
        )
    }

    /// Execute an in-place forward split-complex 1D FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn forward_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_split_with_stack(re, im, workspace.stack_for(self.split_scratch_req()))
    }

    /// Execute an unnormalized in-place inverse split-complex 1D FFT using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn inverse_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_split_with_stack(re, im, workspace.stack_for(self.split_scratch_req()))
    }

    /// Execute a `1 / N`-scaled in-place inverse split-complex 1D FFT using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    #[inline]
    pub fn inverse_normalized_split_with(
        &self,
        re: &mut [F],
        im: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_normalized_split_with_stack(
            re,
            im,
            workspace.stack_for(self.split_scratch_req()),
        )
    }

    /// Convenience in-place split-complex transform in `direction` (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn process_split_in_place(
        &self,
        re: &mut [F],
        im: &mut [F],
        direction: Direction,
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.process_split_with_stack(re, im, direction, MemStack::new(&mut mem))
    }

    /// Convenience in-place forward split-complex transform (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn forward_split_in_place(&self, re: &mut [F], im: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.forward_split_with_stack(re, im, MemStack::new(&mut mem))
    }

    /// Convenience unnormalized in-place inverse split-complex transform (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn inverse_split_in_place(&self, re: &mut [F], im: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.inverse_split_with_stack(re, im, MemStack::new(&mut mem))
    }

    /// Convenience `1 / N`-scaled in-place inverse split-complex transform (allocates scratch once).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `re.len() != self.len()` or `im.len() != self.len()`.
    pub fn inverse_normalized_split_in_place(
        &self,
        re: &mut [F],
        im: &mut [F],
    ) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.split_scratch_req());
        self.inverse_normalized_split_with_stack(re, im, MemStack::new(&mut mem))
    }
}
