//! Real-to-real Discrete Cosine Transforms (DCT I–IV) and Discrete Sine Transforms (DST I–IV)
//! in `O(N log N)` via [`FftPlan`] and [`RfftPlan`].
//!
//! All unnormalized and orthonormal definitions match `scipy.fft.dct` / `scipy.fft.dst`
//! and FFTW3 (`REDFT00`/`10`/`01`/`11`, `RODFT00`/`10`/`01`/`11`).

use alloc::format;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};

use crate::kernels::assume_init_slice_mut;
use crate::kernels::portable::cmul;
use crate::plan1d::check_stack;
use crate::plan2d::{
    padded_trans_stride, transpose_real_strided_from_uninit, transpose_real_strided_uninit,
};
use crate::workspace::alloc_scratch_buffer;
use crate::{Direction, FftError, FftPlan, FftWorkspace, RfftPlan};

/// Normalization mode for Discrete Cosine and Sine Transforms (`DctPlan` / `DstPlan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DctNorm {
    /// Standard unnormalized FFTW3 / `scipy.fft.{dct,dst}(..., norm=None)` scaling.
    #[default]
    Unnormalized,

    /// Orthonormal / unitary scaling (`Q^T Q = I`), matching `scipy.fft.{dct,dst}(..., norm="ortho")`.
    Ortho,
}

/// Variant of the Discrete Cosine Transform (Types I–IV).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DctType {
    /// DCT-I (`REDFT00`, Chebyshev nodes, requires `N >= 2`). Self-inverse when orthonormal.
    Type1,

    /// DCT-II (`REDFT10`, the standard DCT). Inverse is [`DctType::Type3`].
    Type2,

    /// DCT-III (`REDFT01`, inverse of DCT-II).
    Type3,

    /// DCT-IV (`REDFT11`, MDCT/filterbank building block). Self-inverse when orthonormal.
    Type4,
}

/// Variant of the Discrete Sine Transform (Types I–IV).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DstType {
    /// DST-I (`RODFT00`, Dirichlet boundary Poisson solver). Self-inverse when orthonormal.
    Type1,

    /// DST-II (`RODFT10`). Inverse is [`DstType::Type3`].
    Type2,

    /// DST-III (`RODFT01`, inverse of DST-II).
    Type3,

    /// DST-IV (`RODFT11`). Self-inverse when orthonormal.
    Type4,
}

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

/// Precomputed separable 2D Discrete Cosine Transform plan (DCT I–IV) over row-major `rows x cols` data.
#[derive(Clone, Debug)]
pub struct DctPlan2D<F: Float> {
    rows: usize,
    cols: usize,
    row_plan: Arc<DctPlan<F>>,
    col_plan: Arc<DctPlan<F>>,
}

impl<F: Float> DctPlan2D<F> {
    /// Construct a 2D DCT plan of shape `(rows, cols)` for `dct_type` and normalization `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`,
    /// [`FftError::LengthTooSmall`] if `dct_type == DctType::Type1` and either dimension is `< 2`,
    /// or [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn new(
        rows: usize,
        cols: usize,
        dct_type: DctType,
        norm: DctNorm,
    ) -> Result<Self, FftError> {
        let row_plan = Arc::new(DctPlan::new(cols, dct_type, norm)?);
        let col_plan = if rows == cols {
            Arc::clone(&row_plan)
        } else {
            Arc::new(DctPlan::new(rows, dct_type, norm)?)
        };

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D DCT plan directly from pre-built 1D row (`cols`) and column (`rows`)
    /// subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn from_plans(
        row_plan: Arc<DctPlan<F>>,
        col_plan: Arc<DctPlan<F>>,
    ) -> Result<Self, FftError> {
        let rows = col_plan.len();
        let cols = row_plan.len();

        rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        cols.checked_mul(padded_trans_stride(rows))
            .ok_or(FftError::SizeOverflow)?;

        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
        })
    }

    /// Dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total element count `rows * cols`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the 1D row plan (length `cols`).
    #[must_use]
    #[inline]
    pub fn row_plan(&self) -> &DctPlan<F> {
        &self.row_plan
    }

    /// Borrow the 1D column plan (length `rows`).
    #[must_use]
    #[inline]
    pub fn col_plan(&self) -> &DctPlan<F> {
        &self.col_plan
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let mut bytes = size_of::<Self>() + self.row_plan.estimated_bytes();

        if !Arc::ptr_eq(&self.row_plan, &self.col_plan) {
            bytes += self.col_plan.estimated_bytes();
        }

        bytes
    }

    /// Scratch requirement for [`Self::process_with_stack`] and [`Self::process_in_place_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        let trans_stride = padded_trans_stride(self.rows);
        let trans = StackReq::new::<F>(self.cols * trans_stride);
        let inner = StackReq::any_of(&[
            self.row_plan.in_place_scratch_req(),
            self.col_plan.in_place_scratch_req(),
        ]);

        trans.and(inner)
    }

    /// Execute the 2D DCT from `input` into `output` using caller-owned scratch.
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
        let total = self.len();
        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        if output.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for (in_row, out_row) in input
            .chunks_exact(self.cols)
            .zip(output.chunks_exact_mut(self.cols))
        {
            self.row_plan.process_unchecked(in_row, out_row, rest);
        }

        transpose_real_strided_uninit(
            output,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                output,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DCT in place on `data` using caller-owned scratch.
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
        let total = self.len();
        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for row in data.chunks_exact_mut(self.cols) {
            self.row_plan.process_in_place_with_stack(row, rest)?;
        }

        transpose_real_strided_uninit(
            data,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                data,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DCT from `input` into `output` using a reusable [`FftWorkspace`].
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

    /// Execute the 2D DCT in place on `data` using a reusable [`FftWorkspace`].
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

    /// Convenience allocating 2D DCT returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.len()];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Convenience allocating in-place 2D DCT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(&self, data: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_in_place_with_stack(data, MemStack::new(&mut mem))
    }
}

/// Precomputed separable 2D Discrete Sine Transform plan (DST I–IV) over row-major `rows x cols` data.
#[derive(Clone, Debug)]
pub struct DstPlan2D<F: Float> {
    rows: usize,
    cols: usize,
    row_plan: Arc<DstPlan<F>>,
    col_plan: Arc<DstPlan<F>>,
}

impl<F: Float> DstPlan2D<F> {
    /// Construct a 2D DST plan of shape `(rows, cols)` for `dst_type` and normalization `norm`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `rows == 0` or `cols == 0`, or
    /// [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn new(
        rows: usize,
        cols: usize,
        dst_type: DstType,
        norm: DctNorm,
    ) -> Result<Self, FftError> {
        let row_plan = Arc::new(DstPlan::new(cols, dst_type, norm)?);
        let col_plan = if rows == cols {
            Arc::clone(&row_plan)
        } else {
            Arc::new(DstPlan::new(rows, dst_type, norm)?)
        };

        Self::from_plans(row_plan, col_plan)
    }

    /// Construct a 2D DST plan directly from pre-built 1D row (`cols`) and column (`rows`)
    /// subplans, sharing their twiddle allocations via `Arc`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::SizeOverflow`] if grid or internal scratch dimensions overflow `usize`.
    pub fn from_plans(
        row_plan: Arc<DstPlan<F>>,
        col_plan: Arc<DstPlan<F>>,
    ) -> Result<Self, FftError> {
        let rows = col_plan.len();
        let cols = row_plan.len();

        rows.checked_mul(cols).ok_or(FftError::SizeOverflow)?;
        cols.checked_mul(padded_trans_stride(rows))
            .ok_or(FftError::SizeOverflow)?;

        Ok(Self {
            rows,
            cols,
            row_plan,
            col_plan,
        })
    }

    /// Dimensions `(rows, cols)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total element count `rows * cols`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow the 1D row plan (length `cols`).
    #[must_use]
    #[inline]
    pub fn row_plan(&self) -> &DstPlan<F> {
        &self.row_plan
    }

    /// Borrow the 1D column plan (length `rows`).
    #[must_use]
    #[inline]
    pub fn col_plan(&self) -> &DstPlan<F> {
        &self.col_plan
    }

    /// Estimated heap memory footprint of this plan in bytes.
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let mut bytes = size_of::<Self>() + self.row_plan.estimated_bytes();

        if !Arc::ptr_eq(&self.row_plan, &self.col_plan) {
            bytes += self.col_plan.estimated_bytes();
        }

        bytes
    }

    /// Scratch requirement for [`Self::process_with_stack`] and [`Self::process_in_place_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        let trans_stride = padded_trans_stride(self.rows);
        let trans = StackReq::new::<F>(self.cols * trans_stride);
        let inner = StackReq::any_of(&[
            self.row_plan.in_place_scratch_req(),
            self.col_plan.in_place_scratch_req(),
        ]);

        trans.and(inner)
    }

    /// Execute the 2D DST from `input` into `output` using caller-owned scratch.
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
        let total = self.len();
        if input.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: input.len(),
            });
        }

        if output.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: output.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for (in_row, out_row) in input
            .chunks_exact(self.cols)
            .zip(output.chunks_exact_mut(self.cols))
        {
            self.row_plan.process_unchecked(in_row, out_row, rest);
        }

        transpose_real_strided_uninit(
            output,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                output,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DST in place on `data` using caller-owned scratch.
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
        let total = self.len();
        if data.len() != total {
            return Err(FftError::LengthMismatch {
                expected: total,
                actual: data.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let trans_stride = padded_trans_stride(self.rows);
        let (transposed, rest) = stack.make_uninit::<F>(self.cols * trans_stride);

        for row in data.chunks_exact_mut(self.cols) {
            self.row_plan.process_in_place_with_stack(row, rest)?;
        }

        transpose_real_strided_uninit(
            data,
            self.cols,
            transposed,
            trans_stride,
            self.rows,
            self.cols,
        );

        for col_padded in transposed.chunks_exact_mut(trans_stride) {
            // SAFETY: `transpose_real_strided_uninit` initialized `col_padded[..self.rows]`.
            let col = unsafe { assume_init_slice_mut(&mut col_padded[..self.rows]) };
            self.col_plan.process_in_place_with_stack(col, rest)?;
        }

        // SAFETY: `transposed[c * trans_stride + r]` for `c < self.cols, r < self.rows` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(
                transposed,
                trans_stride,
                data,
                self.cols,
                self.cols,
                self.rows,
            );
        }

        Ok(())
    }

    /// Execute the 2D DST from `input` into `output` using a reusable [`FftWorkspace`].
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

    /// Execute the 2D DST in place on `data` using a reusable [`FftWorkspace`].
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

    /// Convenience allocating 2D DST returning a new `Vec<F>`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn process(&self, input: &[F]) -> Result<Vec<F>, FftError> {
        let mut out = vec![F::ZERO; self.len()];
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_with_stack(input, &mut out, MemStack::new(&mut mem))?;

        Ok(out)
    }

    /// Convenience allocating in-place 2D DST.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `data.len() != self.len()`.
    pub fn process_in_place(&self, data: &mut [F]) -> Result<(), FftError> {
        let mut mem = alloc_scratch_buffer(self.scratch_req());
        self.process_in_place_with_stack(data, MemStack::new(&mut mem))
    }
}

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
