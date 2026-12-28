//! 1D Discrete Sine Transform plans (DST I–IV).

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::plan1d::check_stack;
use crate::workspace::alloc_scratch_buffer;
use crate::{FftError, FftWorkspace, RfftPlan};

use super::{DctNorm, DctPlan, DctType, DstType};

#[derive(Clone, Debug)]
enum DstInner<F: Float> {
    Type1 { rfft: RfftPlan<F>, out_scale: F },
    ViaDct(DctPlan<F>),
}

/// Precomputed 1D Discrete Sine Transform plan (DST-I, DST-II, DST-III, or DST-IV).
///
/// Supports both unnormalized ([`DctNorm::Unnormalized`], matching FFTW3 / `scipy.fft.dst(..., norm=None)`)
/// and strictly orthonormal ([`DctNorm::Ortho`], matching `scipy.fft.dst(..., norm="ortho")`) modes.
#[derive(Clone, Debug)]
pub struct DstPlan<F: Float> {
    len: usize,
    dst_type: DstType,
    norm: DctNorm,
    inner: DstInner<F>,
}

impl<F: Float> DstPlan<F> {
    /// Construct a DST plan of length `len >= 1` for `dst_type` and normalization `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`.
    pub fn new(len: usize, dst_type: DstType, norm: DctNorm) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        let inner = match dst_type {
            DstType::Type1 => {
                let m2 = len
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or(FftError::SizeOverflow)?;

                let out_scale = if norm == DctNorm::Ortho {
                    F::from_f64(-1.0 / (m2 as f64).sqrt())
                } else {
                    -F::ONE
                };

                DstInner::Type1 {
                    rfft: RfftPlan::new(m2)?,
                    out_scale,
                }
            }
            DstType::Type2 => DstInner::ViaDct(DctPlan::new(len, DctType::Type2, norm)?),
            DstType::Type3 => DstInner::ViaDct(DctPlan::new(len, DctType::Type3, norm)?),
            DstType::Type4 => DstInner::ViaDct(DctPlan::new(len, DctType::Type4, norm)?),
        };

        Ok(Self {
            len,
            dst_type,
            norm,
            inner,
        })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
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
        let own = size_of::<Self>();

        match &self.inner {
            DstInner::Type1 { rfft, .. } => own + rfft.estimated_bytes(),
            DstInner::ViaDct(dct) => own + dct.estimated_bytes(),
        }
    }

    /// Scratch requirement for [`Self::process_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        match &self.inner {
            DstInner::Type1 { rfft, .. } => StackReq::new::<F>(rfft.len())
                .and(StackReq::new::<Complex<F>>(rfft.spectrum_len()))
                .and(rfft.forward_scratch_req()),
            DstInner::ViaDct(dct) => StackReq::new::<F>(self.len).and(dct.scratch_req()),
        }
    }

    /// Scratch requirement for [`Self::process_in_place_with_stack`].
    #[must_use]
    #[inline]
    pub fn in_place_scratch_req(&self) -> StackReq {
        StackReq::new::<F>(self.len).and(self.scratch_req())
    }

    /// Execute the DST from `input` into `output` using caller-owned scratch (zero heap allocations).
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

        self.process_unchecked(input, output, stack);

        Ok(())
    }

    pub(crate) fn process_unchecked(&self, input: &[F], output: &mut [F], stack: &mut MemStack) {
        let n = self.len;

        match &self.inner {
            DstInner::Type1 { rfft, out_scale } => {
                let m2 = rfft.len();
                let spec_len = rfft.spectrum_len();
                let (u_uninit, rest) = stack.make_uninit::<F>(m2);
                let (spec_uninit, rest) = rest.make_uninit::<Complex<F>>(spec_len);

                u_uninit[0].write(F::ZERO);
                u_uninit[n + 1].write(F::ZERO);

                for i in 0..n {
                    let v = input[i];
                    u_uninit[i + 1].write(v);
                    u_uninit[m2 - (i + 1)].write(-v);
                }

                // SAFETY: `0`, `1..=n`, `n+1`, and `n+2..m2` cover all `m2 = 2*(n+1)` slots.
                let u = unsafe { assume_init_slice_mut(u_uninit) };

                for s in spec_uninit.iter_mut() {
                    s.write(Complex::new(F::ZERO, F::ZERO));
                }

                // SAFETY: initialized above.
                let spec = unsafe { assume_init_slice_mut(spec_uninit) };

                rfft.forward_with_stack(u, spec, rest)
                    .expect("validated DST-I scratch");

                let scale = *out_scale;

                for k in 0..n {
                    output[k] = spec[k + 1].im * scale;
                }
            }

            DstInner::ViaDct(dct) => {
                let (tmp_uninit, rest) = stack.make_uninit::<F>(n);

                match self.dst_type {
                    DstType::Type2 | DstType::Type4 => {
                        for (i, dst) in tmp_uninit.iter_mut().enumerate() {
                            let v = input[i];
                            dst.write(if i & 1 == 1 { -v } else { v });
                        }

                        // SAFETY: all `n` slots initialized above.
                        let tmp = unsafe { assume_init_slice_mut(tmp_uninit) };

                        dct.process_unchecked(tmp, output, rest);
                        output.reverse();
                    }

                    DstType::Type3 => {
                        for (i, dst) in tmp_uninit.iter_mut().enumerate() {
                            dst.write(input[n - 1 - i]);
                        }

                        // SAFETY: all `n` slots initialized above.
                        let tmp = unsafe { assume_init_slice_mut(tmp_uninit) };

                        dct.process_unchecked(tmp, output, rest);

                        for (k, y) in output.iter_mut().enumerate() {
                            if k & 1 == 1 {
                                *y = -*y;
                            }
                        }
                    }

                    DstType::Type1 => unreachable!(),
                }
            }
        }
    }

    /// Execute the DST in place on `buffer` using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::in_place_scratch_req`].
    pub fn process_in_place_with_stack(
        &self,
        buffer: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if buffer.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: buffer.len(),
            });
        }

        check_stack(stack, self.in_place_scratch_req())?;

        let (out_uninit, rest) = stack.make_uninit::<F>(self.len);
        for slot in out_uninit.iter_mut() {
            slot.write(F::ZERO);
        }

        // SAFETY: initialized above.
        let out = unsafe { assume_init_slice_mut(out_uninit) };

        self.process_unchecked(buffer, out, rest);
        buffer.copy_from_slice(out);

        Ok(())
    }

    /// Execute the DST from `input` into `output` using a reusable [`FftWorkspace`].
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

    /// Execute the DST in place on `buffer` using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    #[inline]
    pub fn process_in_place_with(
        &self,
        buffer: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_in_place_with_stack(buffer, workspace.stack_for(self.in_place_scratch_req()))
    }

    /// Convenience allocating in-place DST.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn process_in_place(&self, buffer: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.in_place_scratch_req());
        self.process_in_place_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Convenience allocating DST returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.len];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }
}
