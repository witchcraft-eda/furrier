//! 1D real-to-complex (`RFFT`) and complex-to-real (`IRFFT`) plans.

use core::mem::{align_of, offset_of, size_of};

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels;
use crate::plan1d::check_stack;
use crate::rfft_odd::OddRfftPlan;
use crate::twiddle::half_twiddle;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace, Normalization};

/// View `2 * half` contiguous real scalars as `half` complex numbers without copying.
///
/// # Safety
/// `input.len()` must be at least `2 * half`.
#[inline]
unsafe fn as_complex_slice<F: Float>(input: &[F], half: usize) -> &[Complex<F>] {
    const {
        assert!(size_of::<Complex<F>>() == 2 * size_of::<F>());
        assert!(align_of::<Complex<F>>() == align_of::<F>());
        assert!(offset_of!(Complex<F>, re) == 0);
        assert!(offset_of!(Complex<F>, im) == size_of::<F>());
    }

    debug_assert!(input.len() >= 2 * half);

    // SAFETY: `Complex<F>` is `#[repr(C)] { re: F, im: F }` with identical alignment and exact
    // 2-element stride (asserted at compile time above), and `input` holds `>= 2 * half` values.
    unsafe { core::slice::from_raw_parts(input.as_ptr().cast::<Complex<F>>(), half) }
}

/// View `2 * half` contiguous mutable real scalars as `half` mutable complex numbers without copying.
///
/// # Safety
/// `output.len()` must be at least `2 * half`.
#[inline]
unsafe fn as_complex_slice_mut<F: Float>(output: &mut [F], half: usize) -> &mut [Complex<F>] {
    const {
        assert!(size_of::<Complex<F>>() == 2 * size_of::<F>());
        assert!(align_of::<Complex<F>>() == align_of::<F>());
        assert!(offset_of!(Complex<F>, re) == 0);
        assert!(offset_of!(Complex<F>, im) == size_of::<F>());
    }

    debug_assert!(output.len() >= 2 * half);

    // SAFETY: `Complex<F>` is `#[repr(C)] { re: F, im: F }` with identical alignment and exact
    // 2-element stride (asserted at compile time above), and `output` holds `>= 2 * half` values.
    unsafe { core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<F>>(), half) }
}

#[derive(Clone, Debug)]
enum RfftInner<F: Float> {
    Trivial,
    Even {
        half: usize,
        plan: Arc<FftPlan<F>>,
        twiddles_fwd: Vec<Complex<F>>,
    },
    OddNative(OddRfftPlan<F>),
    OddComplex {
        plan: Arc<FftPlan<F>>,
    },
}

/// Precomputed 1D real-to-complex FFT plan for any length `N >= 1`.
///
/// Maps `N` real samples to `N / 2 + 1` Hermitian-packed complex frequency bins
/// (and back). Even lengths use the `N / 2`-point complex packing algorithm
/// for roughly 2× speed and half the working memory; odd lengths use a native
/// real-valued half-spectrum Stockham / Rader / composite path avoiding the 2×
/// full-complex fallback.
///
/// Like [`FftPlan`], transforms are unnormalized; use
/// [`Self::inverse_normalized_with_stack`] or [`Self::inverse_normalized`]
/// to scale the inverse by `1 / N`.
#[derive(Clone, Debug)]
pub struct RfftPlan<F: Float> {
    len: usize,
    inner: RfftInner<F>,
}

impl<F: Float> RfftPlan<F> {
    /// Construct a reusable 1D real FFT plan for real length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`.
    pub fn new(len: usize) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if len == 1 {
            return Ok(Self {
                len,
                inner: RfftInner::Trivial,
            });
        }

        if len.is_multiple_of(2) {
            let half = len / 2;
            let plan = Arc::new(FftPlan::new(half)?);
            Ok(Self::from_even_plan(len, plan))
        } else {
            let odd = OddRfftPlan::new(len, None)?;
            Ok(Self {
                len,
                inner: RfftInner::OddNative(odd),
            })
        }
    }

    /// Construct a reusable 1D real FFT plan consulting a host-calibrated [`crate::FftWisdom`]
    /// table (works in `no_std + alloc` without [`crate::Planner`]).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`.
    pub fn with_wisdom(len: usize, wisdom: &crate::FftWisdom) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if len == 1 {
            return Ok(Self {
                len,
                inner: RfftInner::Trivial,
            });
        }

        if len.is_multiple_of(2) {
            let half = len / 2;
            let plan = Arc::new(FftPlan::with_wisdom(half, wisdom)?);
            Ok(Self::from_even_plan(len, plan))
        } else {
            let odd = OddRfftPlan::new(len, Some(wisdom))?;
            Ok(Self {
                len,
                inner: RfftInner::OddNative(odd),
            })
        }
    }

    /// Construct an even-length 1D RFFT plan sharing an existing half-length complex [`FftPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] if `len` is not even or `len == 0`, or
    /// [`FftError::LengthMismatch`] if `plan.len() != len / 2`.
    pub fn from_even_complex_plan(len: usize, plan: Arc<FftPlan<F>>) -> Result<Self, FftError> {
        if len == 0 || !len.is_multiple_of(2) {
            return Err(FftError::InvalidParameter {
                message: "RfftPlan::from_even_complex_plan requires a positive even length".into(),
            });
        }

        if plan.len() != len / 2 {
            return Err(FftError::LengthMismatch {
                expected: len / 2,
                actual: plan.len(),
            });
        }

        Ok(Self::from_even_plan(len, plan))
    }

    /// Construct an odd-length 1D RFFT plan sharing an existing full-length complex [`FftPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] if `len` is even, or [`FftError::LengthMismatch`]
    /// if `plan.len() != len`.
    pub fn from_odd_complex_plan(len: usize, plan: Arc<FftPlan<F>>) -> Result<Self, FftError> {
        if len.is_multiple_of(2) {
            return Err(FftError::InvalidParameter {
                message: "RfftPlan::from_odd_complex_plan requires an odd length".into(),
            });
        }

        if plan.len() != len {
            return Err(FftError::LengthMismatch {
                expected: len,
                actual: plan.len(),
            });
        }

        Ok(Self::from_odd_plan(len, plan))
    }

    pub(crate) fn from_even_plan(len: usize, plan: Arc<FftPlan<F>>) -> Self {
        let half = len / 2;
        debug_assert_eq!(plan.len(), half);

        let twiddles_fwd: Vec<Complex<F>> =
            (0..half).map(|k| half_twiddle(k, half, false)).collect();

        Self {
            len,
            inner: RfftInner::Even {
                half,
                plan,
                twiddles_fwd,
            },
        }
    }

    pub(crate) fn from_odd_plan(len: usize, plan: Arc<FftPlan<F>>) -> Self {
        debug_assert_eq!(plan.len(), len);

        Self {
            len,
            inner: RfftInner::OddComplex { plan },
        }
    }

    /// Real time-domain length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` since valid plans have `len >= 1`.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of Hermitian complex frequency bins `N / 2 + 1`.
    #[must_use]
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.len / 2 + 1
    }

    /// Scratch requirement for [`Self::forward_with_stack`].
    #[must_use]
    #[inline]
    pub fn forward_scratch_req(&self) -> StackReq {
        match &self.inner {
            RfftInner::Trivial => StackReq::EMPTY,
            RfftInner::Even { plan, .. } => plan.scratch_req(),
            RfftInner::OddNative(odd) => odd.forward_scratch_req(),
            RfftInner::OddComplex { plan } => {
                StackReq::new::<Complex<F>>(self.len).and(plan.scratch_req())
            }
        }
    }

    /// Scratch requirement for [`Self::inverse_with_stack`] and [`Self::inverse_normalized_with_stack`].
    #[must_use]
    #[inline]
    pub fn inverse_scratch_req(&self) -> StackReq {
        match &self.inner {
            RfftInner::Trivial => StackReq::EMPTY,
            RfftInner::Even { plan, .. } => plan.scratch_req(),
            RfftInner::OddNative(odd) => odd.inverse_scratch_req(),
            RfftInner::OddComplex { plan } => {
                StackReq::new::<Complex<F>>(self.len).and(plan.scratch_req())
            }
        }
    }

    /// Transform `len` real samples into `spectrum_len` complex bins without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.spectrum_len()`, or [`FftError::ScratchTooSmall`] if `stack`
    /// cannot satisfy [`Self::forward_scratch_req`].
    pub fn forward_with_stack(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let spec_len = self.spectrum_len();
        if output.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.forward_scratch_req())?;

        match &self.inner {
            RfftInner::Trivial => {
                output[0] = Complex::new(input[0], F::ZERO);
                Ok(())
            }
            RfftInner::Even {
                half,
                plan,
                twiddles_fwd,
                ..
            } => {
                match *half {
                    8 => {
                        kernels::codelets::rfft_forward_16(input, output, twiddles_fwd);
                        return Ok(());
                    }
                    16 => {
                        kernels::codelets::rfft_forward_32(input, output, twiddles_fwd);
                        return Ok(());
                    }
                    32 => {
                        if let Some(tw32) = plan.fixed_32_twiddles() {
                            kernels::codelets::rfft_forward_64(input, output, tw32, twiddles_fwd);
                            return Ok(());
                        }
                    }
                    64 => {
                        if let Some(tw64) = plan.fixed_64_twiddles() {
                            kernels::codelets::rfft_forward_128(input, output, tw64, twiddles_fwd);
                            return Ok(());
                        }
                    }
                    128 => {
                        if let Some(tw128) = plan.fixed_128_twiddles() {
                            kernels::codelets::rfft_forward_256(input, output, tw128, twiddles_fwd);
                            return Ok(());
                        }
                    }
                    _ => {}
                }

                // SAFETY: `input.len() == self.len == 2 * half`.
                let packed = unsafe { as_complex_slice(input, *half) };

                plan.process_rfft_forward_even_unchecked(packed, twiddles_fwd, output, stack);

                Ok(())
            }
            RfftInner::OddNative(odd) => {
                odd.forward_unchecked(input, output, stack);
                Ok(())
            }
            RfftInner::OddComplex { plan } => {
                let (mut buf, rest) =
                    stack.make_with(self.len, |i| Complex::new(input[i], F::ZERO));

                plan.process_unchecked(&mut buf, Direction::Forward, rest);
                output.copy_from_slice(&buf[..spec_len]);

                Ok(())
            }
        }
    }

    /// Estimated heap memory footprint of this plan in bytes (used for byte-budgeted caching).
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let own = size_of::<Self>();

        match &self.inner {
            RfftInner::Trivial => own,
            RfftInner::Even {
                plan, twiddles_fwd, ..
            } => own + plan.estimated_bytes() + twiddles_fwd.len() * size_of::<Complex<F>>(),
            RfftInner::OddNative(odd) => own + odd.estimated_bytes(),
            RfftInner::OddComplex { plan } => own + plan.estimated_bytes(),
        }
    }

    /// Transform `spectrum_len` Hermitian complex bins into `len` real samples (unnormalized).
    ///
    /// DC (`spectrum[0]`) and Nyquist (`spectrum[N/2]` for even `N`) imaginary parts are ignored.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.inverse_scaled_with_stack(spectrum, output, None, stack)
    }

    /// Transform `spectrum_len` Hermitian bins into `len` real samples, scaled by `1 / N`
    /// (fused into the output unpack pass).
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.len()`, or [`FftError::ScratchTooSmall`] if `stack` cannot
    /// satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_normalized_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let scale = F::from_f64(1.0 / (self.len as f64));
        self.inverse_scaled_with_stack(spectrum, output, Some(scale), stack)
    }

    pub(crate) fn inverse_scaled_with_stack(
        &self,
        spectrum: &[Complex<F>],
        output: &mut [F],
        scale: Option<F>,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let spec_len = self.spectrum_len();
        if spectrum.len() != spec_len {
            return Err(FftError::LengthMismatch {
                expected: spec_len,
                actual: spectrum.len(),
            });
        }

        if output.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: output.len(),
            });
        }

        check_stack(stack, self.inverse_scratch_req())?;

        match &self.inner {
            RfftInner::Trivial => {
                output[0] = match scale {
                    Some(s) => spectrum[0].re * s,
                    None => spectrum[0].re,
                };
                Ok(())
            }
            RfftInner::Even {
                half,
                plan,
                twiddles_fwd,
            } => {
                match *half {
                    8 => {
                        kernels::codelets::irfft_inverse_16(spectrum, output, twiddles_fwd, scale);
                        return Ok(());
                    }
                    16 => {
                        kernels::codelets::irfft_inverse_32(spectrum, output, twiddles_fwd, scale);
                        return Ok(());
                    }
                    32 => {
                        if let Some(tw32) = plan.fixed_32_twiddles() {
                            kernels::codelets::irfft_inverse_64(
                                spectrum,
                                output,
                                tw32,
                                twiddles_fwd,
                                scale,
                            );
                            return Ok(());
                        }
                    }
                    64 => {
                        if let Some(tw64) = plan.fixed_64_twiddles() {
                            kernels::codelets::irfft_inverse_128(
                                spectrum,
                                output,
                                tw64,
                                twiddles_fwd,
                                scale,
                            );
                            return Ok(());
                        }
                    }
                    128 => {
                        if let Some(tw128) = plan.fixed_128_twiddles() {
                            kernels::codelets::irfft_inverse_256(
                                spectrum,
                                output,
                                tw128,
                                twiddles_fwd,
                                scale,
                            );
                            return Ok(());
                        }
                    }
                    _ => {}
                }

                // SAFETY: `output.len() == self.len == 2 * half`.
                let out_c = unsafe { as_complex_slice_mut(output, *half) };
                plan.process_rfft_inverse_even_unchecked(
                    spectrum,
                    twiddles_fwd,
                    out_c,
                    scale,
                    stack,
                );

                Ok(())
            }
            RfftInner::OddNative(odd) => {
                odd.inverse_scaled_unchecked(spectrum, output, scale, stack);
                Ok(())
            }
            RfftInner::OddComplex { plan } => {
                let (buf_uninit, rest) = stack.make_uninit::<Complex<F>>(self.len);

                buf_uninit[0].write(Complex::new(spectrum[0].re, F::ZERO));
                for k in 1..spec_len {
                    buf_uninit[k].write(spectrum[k]);
                    buf_uninit[self.len - k].write(spectrum[k].conj());
                }

                // SAFETY: `0`, `1..spec_len`, and `spec_len..self.len` cover all `self.len` slots for odd `self.len`.
                let buf = unsafe { kernels::assume_init_slice_mut(buf_uninit) };
                plan.process_unchecked(buf, Direction::Inverse, rest);

                if let Some(s) = scale {
                    for (dst, src) in output.iter_mut().zip(buf.iter()) {
                        *dst = src.re * s;
                    }
                } else {
                    for (dst, src) in output.iter_mut().zip(buf.iter()) {
                        *dst = src.re;
                    }
                }

                Ok(())
            }
        }
    }

    /// Forward 1D real-to-complex FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()` or
    /// `output.len() != self.spectrum_len()`.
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

    /// Unnormalized inverse 1D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.len()`.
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

    /// Normalized (`1 / N`) inverse 1D complex-to-real FFT using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()` or
    /// `output.len() != self.len()`.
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

    /// Convenience allocating forward real-to-complex FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[F]) -> Result<Vec<Complex<F>>, FftError> {
        if input.len() != self.len {
            return Err(FftError::LengthMismatch {
                expected: self.len,
                actual: input.len(),
            });
        }

        let mut out = vec![Complex::new(F::ZERO, F::ZERO); self.spectrum_len()];
        let mut mem = alloc_scratch_buffer(self.forward_scratch_req());
        self.forward_with_stack(input, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating unnormalized complex-to-real IFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()`.
    pub fn inverse(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.len];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Convenience allocating `1 / N`-scaled complex-to-real IFFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `spectrum.len() != self.spectrum_len()`.
    pub fn inverse_normalized(&self, spectrum: &[Complex<F>]) -> Result<Vec<F>, FftError> {
        if spectrum.len() != self.spectrum_len() {
            return Err(FftError::LengthMismatch {
                expected: self.spectrum_len(),
                actual: spectrum.len(),
            });
        }

        let mut out = vec![F::ZERO; self.len];
        let mut mem = alloc_scratch_buffer(self.inverse_scratch_req());
        self.inverse_normalized_with_stack(spectrum, &mut out, MemStack::new(&mut mem))?;
        Ok(out)
    }

    /// Execute forward 1D real-to-complex FFTs across a contiguous batch of real signals
    /// using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// - [`FftError::BatchLengthMismatch`] if `input.len()` is not a multiple of `self.len()`.
    /// - [`FftError::SizeOverflow`] if the expected output batch length overflows `usize`.
    /// - [`FftError::LengthMismatch`] if `output.len()` does not match `(input.len() / self.len()) * self.spectrum_len()`.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::forward_scratch_req`].
    pub fn forward_batch_with_stack(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        if !input.len().is_multiple_of(self.len) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.len,
                actual: input.len(),
            });
        }

        let batch = input.len() / self.len;
        let spec_len = self.spectrum_len();
        let expected_out = batch.checked_mul(spec_len).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            });
        }

        check_stack(stack, self.forward_scratch_req())?;

        for (inp, out) in input
            .chunks_exact(self.len)
            .zip(output.chunks_exact_mut(spec_len))
        {
            self.forward_with_stack(inp, out, stack)?;
        }

        Ok(())
    }

    /// Execute inverse 1D complex-to-real FFTs across a contiguous batch of Hermitian spectra
    /// using caller-owned scratch (zero heap allocations).
    ///
    /// # Errors
    ///
    /// - [`FftError::BatchLengthMismatch`] if `spectra.len()` is not a multiple of `self.spectrum_len()`.
    /// - [`FftError::SizeOverflow`] if the expected output batch length overflows `usize`.
    /// - [`FftError::LengthMismatch`] if `output.len()` does not match `(spectra.len() / self.spectrum_len()) * self.len()`.
    /// - [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::inverse_scratch_req`].
    pub fn inverse_batch_with_stack(
        &self,
        spectra: &[Complex<F>],
        output: &mut [F],
        norm: Normalization,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let spec_len = self.spectrum_len();
        if !spectra.len().is_multiple_of(spec_len) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_len,
                actual: spectra.len(),
            });
        }

        let batch = spectra.len() / spec_len;
        let expected_out = batch.checked_mul(self.len).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            });
        }

        check_stack(stack, self.inverse_scratch_req())?;

        let ortho_scale = norm
            .scale_factor(Direction::Inverse, self.len)
            .map(F::from_f64);

        for (spec, out) in spectra
            .chunks_exact(spec_len)
            .zip(output.chunks_exact_mut(self.len))
        {
            match norm {
                Normalization::Unnormalized => self.inverse_with_stack(spec, out, stack)?,
                Normalization::Normalized => {
                    self.inverse_normalized_with_stack(spec, out, stack)?;
                }
                Normalization::Ortho => {
                    self.inverse_with_stack(spec, out, stack)?;
                    if let Some(s) = ortho_scale {
                        for v in out.iter_mut() {
                            *v *= s;
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Execute forward 1D real-to-complex FFTs across a contiguous batch using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::BatchLengthMismatch`] if `input.len()` is not a multiple of `self.len()`.
    /// - [`FftError::SizeOverflow`] if the expected output batch length overflows `usize`.
    /// - [`FftError::LengthMismatch`] if `output.len()` does not match `(input.len() / self.len()) * self.spectrum_len()`.
    #[inline]
    pub fn forward_batch_with(
        &self,
        input: &[F],
        output: &mut [Complex<F>],
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.forward_batch_with_stack(
            input,
            output,
            workspace.stack_for(self.forward_scratch_req()),
        )
    }

    /// Execute inverse 1D complex-to-real FFTs across a contiguous batch using [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// - [`FftError::BatchLengthMismatch`] if `spectra.len()` is not a multiple of `self.spectrum_len()`.
    /// - [`FftError::SizeOverflow`] if the expected output batch length overflows `usize`.
    /// - [`FftError::LengthMismatch`] if `output.len()` does not match `(spectra.len() / self.spectrum_len()) * self.len()`.
    #[inline]
    pub fn inverse_batch_with(
        &self,
        spectra: &[Complex<F>],
        output: &mut [F],
        norm: Normalization,
        workspace: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.inverse_batch_with_stack(
            spectra,
            output,
            norm,
            workspace.stack_for(self.inverse_scratch_req()),
        )
    }
}
