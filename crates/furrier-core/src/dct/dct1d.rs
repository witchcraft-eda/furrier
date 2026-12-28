//! 1D Discrete Cosine Transform plans (DCT I–IV).

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::kernels::portable::cmul;
use crate::plan1d::check_stack;
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace, RfftPlan};

use super::{DctNorm, DctType};

#[inline]
fn unit_exp_pi<F: Float>(angle_pi: f64) -> Complex<F> {
    let (s, c) = angle_pi.sin_cos_pi();
    Complex::new(F::from_f64(c), F::from_f64(s))
}

#[derive(Clone, Debug)]
enum DctInner<F: Float> {
    Trivial,
    Type1 {
        rfft: RfftPlan<F>,
        ortho_scale: F,
        ortho_end_scale: F,
    },
    Type2 {
        rfft: RfftPlan<F>,
        /// Pre-scaled twiddles (`2 * exp(-i*pi*k/(2N))` for unnormalized,
        /// `sqrt(2/N) * exp(-i*pi*k/(2N))` for orthonormal).
        twiddles: Vec<Complex<F>>,
        scale0: F,
    },
    Type3 {
        rfft: RfftPlan<F>,
        twiddles: Vec<Complex<F>>,
        out_scale: F,
    },
    Type4Even {
        half: usize,
        fft: FftPlan<F>,
        pre_twiddles: Vec<Complex<F>>,
        post_twiddles: Vec<Complex<F>>,
        out_scale: F,
    },
    Type4Odd {
        fft: FftPlan<F>,
        pre_twiddles: Vec<Complex<F>>,
        post_twiddles: Vec<Complex<F>>,
        out_scale: F,
    },
}

/// Precomputed 1D Discrete Cosine Transform plan (DCT-I, DCT-II, DCT-III, or DCT-IV).
///
/// Supports both unnormalized ([`DctNorm::Unnormalized`], matching FFTW3 / `scipy.fft.dct(..., norm=None)`)
/// and strictly orthonormal ([`DctNorm::Ortho`], matching `scipy.fft.dct(..., norm="ortho")`) modes.
#[derive(Clone, Debug)]
pub struct DctPlan<F: Float> {
    len: usize,
    dct_type: DctType,
    norm: DctNorm,
    inner: DctInner<F>,
}

impl<F: Float> DctPlan<F> {
    /// Construct a DCT plan of length `len` for `dct_type` and normalization `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or [`FftError::LengthTooSmall`]
    /// when `dct_type == DctType::Type1` and `len < 2`.
    pub fn new(len: usize, dct_type: DctType, norm: DctNorm) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if dct_type == DctType::Type1 && len < 2 {
            return Err(FftError::LengthTooSmall {
                min: 2,
                actual: len,
            });
        }

        let ortho = norm == DctNorm::Ortho;

        let inner = match dct_type {
            DctType::Type1 => {
                let m2 = (len - 1).checked_mul(2).ok_or(FftError::SizeOverflow)?;
                let rfft = RfftPlan::new(m2)?;

                DctInner::Type1 {
                    rfft,
                    ortho_scale: F::from_f64(1.0 / (m2 as f64).sqrt()),
                    ortho_end_scale: F::from_f64(1.0 / ((m2 as f64) * 2.0).sqrt()),
                }
            }

            DctType::Type2 => {
                if len == 1 {
                    DctInner::Trivial
                } else {
                    let rfft = RfftPlan::new(len)?;
                    let spec_len = rfft.spectrum_len();
                    let (scale0_f64, scale_f64) = match norm {
                        DctNorm::Unnormalized => (2.0, 2.0),
                        DctNorm::Ortho => (
                            2.0 / (4.0 * (len as f64)).sqrt(),
                            2.0 / (2.0 * (len as f64)).sqrt(),
                        ),
                    };

                    let twiddles: Vec<Complex<F>> = (0..spec_len)
                        .map(|k| {
                            let angle_pi = -(k as f64) / (2.0 * (len as f64));
                            let (s, c) = angle_pi.sin_cos_pi();
                            Complex::new(F::from_f64(c * scale_f64), F::from_f64(s * scale_f64))
                        })
                        .collect();

                    DctInner::Type2 {
                        rfft,
                        twiddles,
                        scale0: F::from_f64(scale0_f64),
                    }
                }
            }

            DctType::Type3 => {
                if len == 1 {
                    DctInner::Trivial
                } else {
                    let rfft = RfftPlan::new(len)?;
                    let spec_len = rfft.spectrum_len();
                    let twiddles: Vec<Complex<F>> = (0..spec_len)
                        .map(|k| unit_exp_pi((k as f64) / (2.0 * (len as f64))))
                        .collect();

                    let out_scale = if ortho {
                        F::from_f64(1.0 / (2.0 * (len as f64)).sqrt())
                    } else {
                        F::ONE
                    };

                    DctInner::Type3 {
                        rfft,
                        twiddles,
                        out_scale,
                    }
                }
            }

            DctType::Type4 => {
                let out_scale = if ortho {
                    F::from_f64((2.0 / (len as f64)).sqrt())
                } else {
                    F::from_f64(2.0)
                };

                if len == 1 {
                    DctInner::Trivial
                } else if len.is_multiple_of(2) {
                    let half = len / 2;
                    let fft = FftPlan::new(half)?;
                    let pre_twiddles: Vec<Complex<F>> = (0..half)
                        .map(|m| unit_exp_pi(-((4 * m + 1) as f64) / (4.0 * (len as f64))))
                        .collect();
                    let post_twiddles: Vec<Complex<F>> = (0..half)
                        .map(|r| unit_exp_pi(-(r as f64) / (len as f64)))
                        .collect();

                    DctInner::Type4Even {
                        half,
                        fft,
                        pre_twiddles,
                        post_twiddles,
                        out_scale,
                    }
                } else {
                    let two_n = len.checked_mul(2).ok_or(FftError::SizeOverflow)?;
                    let fft = FftPlan::new(two_n)?;
                    let pre_twiddles: Vec<Complex<F>> = (0..len)
                        .map(|n| unit_exp_pi(-((2 * n + 1) as f64) / (4.0 * (len as f64))))
                        .collect();
                    let post_twiddles: Vec<Complex<F>> = (0..len)
                        .map(|k| unit_exp_pi(-(k as f64) / (2.0 * (len as f64))))
                        .collect();

                    DctInner::Type4Odd {
                        fft,
                        pre_twiddles,
                        post_twiddles,
                        out_scale,
                    }
                }
            }
        };

        Ok(Self {
            len,
            dct_type,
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
        let own = size_of::<Self>();
        let elem = size_of::<Complex<F>>();

        match &self.inner {
            DctInner::Trivial => own,
            DctInner::Type1 { rfft, .. } => own + rfft.estimated_bytes(),
            DctInner::Type2 { rfft, twiddles, .. } | DctInner::Type3 { rfft, twiddles, .. } => {
                own + rfft.estimated_bytes() + twiddles.len() * elem
            }
            DctInner::Type4Even {
                fft,
                pre_twiddles,
                post_twiddles,
                ..
            }
            | DctInner::Type4Odd {
                fft,
                pre_twiddles,
                post_twiddles,
                ..
            } => own + fft.estimated_bytes() + (pre_twiddles.len() + post_twiddles.len()) * elem,
        }
    }

    /// Scratch requirement for [`Self::process_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        match &self.inner {
            DctInner::Trivial => StackReq::EMPTY,
            DctInner::Type1 { rfft, .. } => StackReq::new::<F>(rfft.len())
                .and(StackReq::new::<Complex<F>>(rfft.spectrum_len()))
                .and(rfft.forward_scratch_req()),
            DctInner::Type2 { rfft, .. } => StackReq::new::<F>(self.len)
                .and(StackReq::new::<Complex<F>>(rfft.spectrum_len()))
                .and(rfft.forward_scratch_req()),
            DctInner::Type3 { rfft, .. } => StackReq::new::<Complex<F>>(rfft.spectrum_len())
                .and(StackReq::new::<F>(self.len))
                .and(rfft.inverse_scratch_req()),
            DctInner::Type4Even { half, fft, .. } => {
                StackReq::new::<Complex<F>>(*half).and(fft.scratch_req())
            }
            DctInner::Type4Odd { fft, .. } => {
                StackReq::new::<Complex<F>>(fft.len()).and(fft.scratch_req())
            }
        }
    }

    /// Execute the DCT from `input` into `output` using caller-owned scratch (zero heap allocations).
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

    /// Scratch requirement for [`Self::process_in_place_with_stack`].
    #[must_use]
    #[inline]
    pub fn in_place_scratch_req(&self) -> StackReq {
        StackReq::new::<F>(self.len).and(self.scratch_req())
    }

    /// Execute the DCT in place on `buffer` using caller-owned scratch (zero heap allocations).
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

    /// Execute the DCT from `input` into `output` using a reusable [`FftWorkspace`].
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

    /// Execute the DCT in place on `buffer` using a reusable [`FftWorkspace`].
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

    /// Convenience allocating in-place DCT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buffer.len() != self.len()`.
    pub fn process_in_place(&self, buffer: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.in_place_scratch_req());
        self.process_in_place_with_stack(buffer, MemStack::new(&mut mem))
    }

    /// Convenience allocating DCT returning a new `Vec<F>`.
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

    pub(crate) fn process_unchecked(&self, input: &[F], output: &mut [F], stack: &mut MemStack) {
        let n = self.len;
        let ortho = self.is_ortho();
        let two = F::from_f64(2.0);

        match &self.inner {
            DctInner::Trivial => {
                output[0] = match self.dct_type {
                    DctType::Type1 => input[0],
                    DctType::Type2 => {
                        if ortho {
                            input[0]
                        } else {
                            two * input[0]
                        }
                    }
                    DctType::Type3 => input[0],
                    DctType::Type4 => {
                        if ortho {
                            input[0]
                        } else {
                            F::from_f64(core::f64::consts::SQRT_2) * input[0]
                        }
                    }
                };
            }

            DctInner::Type1 {
                rfft,
                ortho_scale,
                ortho_end_scale,
            } => {
                let m2 = rfft.len();
                let spec_len = rfft.spectrum_len();
                let (u_uninit, rest) = stack.make_uninit::<F>(m2);
                let (spec_uninit, rest) = rest.make_uninit::<Complex<F>>(spec_len);

                let sqrt2 = F::from_f64(core::f64::consts::SQRT_2);
                let end_in_scale = if ortho { sqrt2 } else { F::ONE };
                u_uninit[0].write(input[0] * end_in_scale);
                u_uninit[n - 1].write(input[n - 1] * end_in_scale);

                for i in 1..(n - 1) {
                    let v = input[i];
                    u_uninit[i].write(v);
                    u_uninit[m2 - i].write(v);
                }

                // SAFETY: `0`, `n - 1`, `1..n-1`, and `n..m2` cover all `m2 = 2*(n-1)` slots.
                let u = unsafe { assume_init_slice_mut(u_uninit) };

                for s in spec_uninit.iter_mut() {
                    s.write(Complex::new(F::ZERO, F::ZERO));
                }

                // SAFETY: initialized immediately above.
                let spec = unsafe { assume_init_slice_mut(spec_uninit) };

                rfft.forward_with_stack(u, spec, rest)
                    .expect("validated DCT-I scratch");

                if ortho {
                    let scale = *ortho_scale;
                    let end_scale = *ortho_end_scale;
                    output[0] = spec[0].re * end_scale;
                    output[n - 1] = spec[n - 1].re * end_scale;

                    for k in 1..(n - 1) {
                        output[k] = spec[k].re * scale;
                    }
                } else {
                    for (dst, src) in output.iter_mut().zip(spec.iter()) {
                        *dst = src.re;
                    }
                }
            }

            DctInner::Type2 {
                rfft,
                twiddles,
                scale0,
            } => {
                let spec_len = rfft.spectrum_len();
                let (v_uninit, rest) = stack.make_uninit::<F>(n);
                let (spec_uninit, rest) = rest.make_uninit::<Complex<F>>(spec_len);

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                let reordered = crate::kernels::avx512_aos::try_dct2_reorder(input, v_uninit);
                #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                let reordered = false;

                if !reordered {
                    let even_count = n.div_ceil(2);
                    for m in 0..even_count {
                        v_uninit[m].write(input[2 * m]);
                    }

                    for m in 0..(n / 2) {
                        v_uninit[n - 1 - m].write(input[2 * m + 1]);
                    }
                }

                // SAFETY: `0..even_count` and `even_count..n` partition `0..n`.
                let v = unsafe { assume_init_slice_mut(v_uninit) };

                spec_uninit.fill(core::mem::MaybeUninit::new(Complex::new(F::ZERO, F::ZERO)));

                // SAFETY: initialized above.
                let spec = unsafe { assume_init_slice_mut(spec_uninit) };

                rfft.forward_with_stack(v, spec, rest)
                    .expect("validated DCT-II scratch");

                #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                let done_post =
                    crate::kernels::avx512_aos::try_dct2_post(spec, twiddles, output, *scale0);
                #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
                let done_post = false;

                if !done_post {
                    output[0] = *scale0 * spec[0].re;
                    let pairs = (n - 1) / 2;
                    for k in 1..=pairs {
                        let prod = cmul(spec[k], twiddles[k]);
                        output[k] = prod.re;
                        output[n - k] = -prod.im;
                    }

                    if n.is_multiple_of(2) {
                        let mid = n / 2;
                        let prod = cmul(spec[mid], twiddles[mid]);
                        output[mid] = prod.re;
                    }
                }
            }

            DctInner::Type3 {
                rfft,
                twiddles,
                out_scale,
            } => {
                let spec_len = rfft.spectrum_len();
                let (spec_uninit, rest) = stack.make_uninit::<Complex<F>>(spec_len);
                let (u_uninit, rest) = rest.make_uninit::<F>(n);

                let dc = if ortho {
                    input[0] * F::from_f64(core::f64::consts::SQRT_2)
                } else {
                    input[0]
                };
                spec_uninit[0].write(Complex::new(dc, F::ZERO));

                let pairs = (n - 1) / 2;
                for k in 1..=pairs {
                    let z = Complex::new(input[k], -input[n - k]);
                    spec_uninit[k].write(cmul(z, twiddles[k]));
                }

                if n.is_multiple_of(2) {
                    let mid = n / 2;
                    spec_uninit[mid].write(Complex::new(
                        input[mid] * F::from_f64(core::f64::consts::SQRT_2),
                        F::ZERO,
                    ));
                }

                // SAFETY: `0`, `1..=pairs`, and `mid` (if even) cover all `spec_len` entries.
                let spec = unsafe { assume_init_slice_mut(spec_uninit) };

                for slot in u_uninit.iter_mut() {
                    slot.write(F::ZERO);
                }

                // SAFETY: initialized above.
                let u = unsafe { assume_init_slice_mut(u_uninit) };

                rfft.inverse_with_stack(spec, u, rest)
                    .expect("validated DCT-III scratch");

                let scale = *out_scale;
                let even_count = n.div_ceil(2);

                for m in 0..even_count {
                    output[2 * m] = u[m] * scale;
                }

                for m in 0..(n / 2) {
                    output[2 * m + 1] = u[n - 1 - m] * scale;
                }
            }

            DctInner::Type4Even {
                half,
                fft,
                pre_twiddles,
                post_twiddles,
                out_scale,
            } => {
                let half = *half;
                let (buf_uninit, rest) = stack.make_uninit::<Complex<F>>(half);

                for m in 0..half {
                    let z = Complex::new(input[2 * m], input[n - 1 - 2 * m]);
                    buf_uninit[m].write(cmul(z, pre_twiddles[m]));
                }

                // SAFETY: all `half` slots initialized above.
                let buf = unsafe { assume_init_slice_mut(buf_uninit) };

                fft.process_unchecked(buf, Direction::Forward, rest);

                let scale = *out_scale;

                for r in 0..half {
                    let w = cmul(buf[r], post_twiddles[r]);
                    output[2 * r] = scale * w.re;
                    output[n - 1 - 2 * r] = -(scale * w.im);
                }
            }

            DctInner::Type4Odd {
                fft,
                pre_twiddles,
                post_twiddles,
                out_scale,
            } => {
                let two_n = fft.len();
                let (buf_uninit, rest) = stack.make_uninit::<Complex<F>>(two_n);
                let zero = Complex::new(F::ZERO, F::ZERO);

                for i in 0..n {
                    let tw = pre_twiddles[i];
                    let x = input[i];
                    buf_uninit[i].write(Complex::new(x * tw.re, x * tw.im));
                }

                for slot in &mut buf_uninit[n..] {
                    slot.write(zero);
                }

                // SAFETY: `0..n` and `n..two_n` cover all `two_n` slots.
                let buf = unsafe { assume_init_slice_mut(buf_uninit) };

                fft.process_unchecked(buf, Direction::Forward, rest);

                let scale = *out_scale;

                for k in 0..n {
                    let w = cmul(buf[k], post_twiddles[k]);
                    output[k] = scale * w.re;
                }
            }
        }
    }
}
