//! Canonical `no_std` IEEE-754 `bfloat16` (`Bf16` / `ComplexBf16`) storage types and
//! FP32-compute FFT plan ([`Bf16FftPlan`]).
//!
//! Unlike IEEE-754 binary16 (`f16`, max `65504.0`), `bfloat16` retains the full 8-bit IEEE-754
//! `f32` exponent range (`~1.18e-38 .. 3.39e+38`), preventing dynamic-range overflow and underflow
//! on high-dynamic-range spectra (`1e±30`) while halving storage bandwidth relative to `f32`.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use broomstick_complex::Complex32;
use dyn_stack::{MemStack, StackReq};

use crate::{Direction, FftError, FftPlan, FftWorkspace, Normalization};

/// Convert an IEEE-754 `f32` to IEEE-754 `bfloat16` raw `u16` bits using exact
/// round-to-nearest-even semantics (preserving signed zero, subnormals, overflow to infinity,
/// full `f32` exponent range, and quiet NaN payloads).
#[must_use]
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let abs_bits = bits & 0x7FFF_FFFF;

    if abs_bits > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }

    if abs_bits == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }

    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;

    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Convert IEEE-754 `bfloat16` raw `u16` bits back to exact `f32`.
#[must_use]
#[inline]
pub const fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Pack a [`Complex32`] into IEEE-754 `bfloat16` `[re_bits, im_bits]`.
#[must_use]
#[inline]
pub fn complex32_to_bf16_bits(z: Complex32) -> [u16; 2] {
    [f32_to_bf16_bits(z.re), f32_to_bf16_bits(z.im)]
}

/// Unpack IEEE-754 `bfloat16` `[re_bits, im_bits]` into exact [`Complex32`].
#[inline]
pub const fn bf16_bits_to_complex32(bits: [u16; 2]) -> Complex32 {
    Complex32::new(bf16_bits_to_f32(bits[0]), bf16_bits_to_f32(bits[1]))
}

/// IEEE-754 `bfloat16` scalar storage wrapper (`1` sign bit, `8` exponent bits, `7` mantissa
/// bits).
///
/// Matches the `f32` dynamic range (`~1e±38`) while halving memory footprint (2 bytes per scalar).
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Bf16(u16);

impl Bf16 {
    /// Positive zero (`+0.0`).
    pub const ZERO: Self = Self(0);

    /// Positive one (`1.0`).
    pub const ONE: Self = Self(0x3F80);

    /// Construct from raw IEEE-754 `bfloat16` bit representation.
    #[must_use]
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Return the underlying raw IEEE-754 `bfloat16` bits.
    #[must_use]
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert from `f32` using exact round-to-nearest-even semantics.
    #[must_use]
    #[inline]
    pub fn from_f32(val: f32) -> Self {
        Self(f32_to_bf16_bits(val))
    }

    /// Widen losslessly to exact `f32`.
    #[must_use]
    #[inline]
    pub const fn to_f32(self) -> f32 {
        bf16_bits_to_f32(self.0)
    }

    /// Returns `true` if the represented value is finite (neither infinite nor NaN).
    #[must_use]
    #[inline]
    pub const fn is_finite(self) -> bool {
        (self.0 & 0x7F80) != 0x7F80
    }

    /// Returns `true` if the represented value is NaN.
    #[must_use]
    #[inline]
    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7FFF) > 0x7F80
    }
}

impl From<Bf16> for f32 {
    #[inline]
    fn from(val: Bf16) -> Self {
        val.to_f32()
    }
}

impl fmt::Debug for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Bf16({:?})", self.to_f32())
    }
}

impl fmt::Display for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

/// Packed IEEE-754 `bfloat16` complex pair (`re`, `im`, 4 bytes total).
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ComplexBf16 {
    /// Real component in IEEE-754 `bfloat16`.
    pub re: Bf16,
    /// Imaginary component in IEEE-754 `bfloat16`.
    pub im: Bf16,
}

impl ComplexBf16 {
    /// Complex zero (`0.0 + 0.0i`).
    pub const ZERO: Self = Self {
        re: Bf16::ZERO,
        im: Bf16::ZERO,
    };

    /// Construct from [`Bf16`] real and imaginary parts.
    #[must_use]
    #[inline]
    pub const fn new(re: Bf16, im: Bf16) -> Self {
        Self { re, im }
    }

    /// Construct from raw `[re_bits, im_bits]`.
    #[must_use]
    #[inline]
    pub const fn from_bits(bits: [u16; 2]) -> Self {
        Self {
            re: Bf16::from_bits(bits[0]),
            im: Bf16::from_bits(bits[1]),
        }
    }

    /// Return raw `[re_bits, im_bits]`.
    #[must_use]
    #[inline]
    pub const fn to_bits(self) -> [u16; 2] {
        [self.re.to_bits(), self.im.to_bits()]
    }

    /// Construct from `(re, im)` `f32` components via round-to-nearest-even.
    #[must_use]
    #[inline]
    pub fn from_f32(re: f32, im: f32) -> Self {
        Self {
            re: Bf16::from_f32(re),
            im: Bf16::from_f32(im),
        }
    }

    /// Construct from [`Complex32`] via round-to-nearest-even.
    #[must_use]
    #[inline]
    pub fn from_complex32(z: Complex32) -> Self {
        Self::from_f32(z.re, z.im)
    }

    /// Widen losslessly to exact [`Complex32`].
    #[inline]
    pub const fn to_complex32(self) -> Complex32 {
        Complex32::new(self.re.to_f32(), self.im.to_f32())
    }

    /// Returns `true` if both real and imaginary components are finite.
    #[must_use]
    #[inline]
    pub const fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl From<ComplexBf16> for Complex32 {
    #[inline]
    fn from(z: ComplexBf16) -> Self {
        z.to_complex32()
    }
}

impl fmt::Debug for ComplexBf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let z = self.to_complex32();
        write!(f, "ComplexBf16({:?}, {:?})", z.re, z.im)
    }
}

/// CPU 1D & batched complex FFT plan operating on [`ComplexBf16`] storage with full `f32`
/// (`FP32`) internal butterfly arithmetic.
///
/// Widens `bfloat16` inputs to `Complex32` inside a caller-supplied [`MemStack`] or
/// [`FftWorkspace`], executes the SIMD-accelerated [`FftPlan<f32>`] kernel, and rounds the result
/// back to [`ComplexBf16`] with exact round-to-nearest-even semantics and strictly zero warm-loop
/// heap allocations.
pub struct Bf16FftPlan {
    inner: FftPlan<f32>,
}

impl fmt::Debug for Bf16FftPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bf16FftPlan")
            .field("len", &self.inner.len())
            .finish()
    }
}

impl Bf16FftPlan {
    /// Construct a `bfloat16`-storage / `f32`-compute 1D FFT plan for arbitrary length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] if `len == 0` or [`FftError::SizeOverflow`] if internal
    /// workspace sizing overflows `usize`.
    pub fn new(len: usize) -> Result<Self, FftError> {
        let inner = FftPlan::<f32>::new(len)?;

        Ok(Self { inner })
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Always `false` for valid plans.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Scratch memory requirement for zero-allocation execution via [`Self::process_with_stack`]
    /// and [`Self::process_batch_with_stack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<Complex32>(self.inner.len()).and(self.inner.scratch_req())
    }

    /// Execute an in-place 1D `BF16`-storage / `FP32`-compute FFT using `stack` with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buf.len() != self.len()`, or
    /// [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_with_stack(
        &self,
        buf: &mut [ComplexBf16],
        direction: Direction,
        normalization: Normalization,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let n = self.inner.len();

        if buf.len() != n {
            return Err(FftError::LengthMismatch {
                expected: n,
                actual: buf.len(),
            });
        }

        let req = self.scratch_req();
        if !stack.can_hold(req) {
            return Err(FftError::ScratchTooSmall {
                required_bytes: req.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }

        let (mut work, sub_stack) = stack.make_with(n, |i| buf[i].to_complex32());

        self.inner
            .process_with_stack(&mut work[..n], direction, sub_stack)?;

        if let Some(scale) = normalization.scale_factor(direction, n) {
            let s = scale as f32;
            for (dst, &src) in buf.iter_mut().zip(work.iter()) {
                *dst = ComplexBf16::from_f32(src.re * s, src.im * s);
            }
        } else {
            for (dst, &src) in buf.iter_mut().zip(work.iter()) {
                *dst = ComplexBf16::from_complex32(src);
            }
        }

        Ok(())
    }

    /// Execute an in-place 1D `BF16`-storage / `FP32`-compute FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `buf.len() != self.len()`.
    pub fn process_with(
        &self,
        buf: &mut [ComplexBf16],
        direction: Direction,
        normalization: Normalization,
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = ws.stack_for(self.scratch_req());
        self.process_with_stack(buf, direction, normalization, stack)
    }

    /// Execute an in-place forward 1D `BF16` FFT using `stack`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with_stack`].
    pub fn forward_with_stack(
        &self,
        buf: &mut [ComplexBf16],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buf, Direction::Forward, Normalization::Unnormalized, stack)
    }

    /// Execute an in-place unnormalized inverse 1D `BF16` FFT using `stack`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with_stack`].
    pub fn inverse_with_stack(
        &self,
        buf: &mut [ComplexBf16],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buf, Direction::Inverse, Normalization::Unnormalized, stack)
    }

    /// Execute an in-place `1 / N`-normalized inverse 1D `BF16` FFT using `stack`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with_stack`].
    pub fn inverse_normalized_with_stack(
        &self,
        buf: &mut [ComplexBf16],
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        self.process_with_stack(buf, Direction::Inverse, Normalization::Normalized, stack)
    }

    /// Execute an in-place forward 1D `BF16` FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn forward_with(
        &self,
        buf: &mut [ComplexBf16],
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(buf, Direction::Forward, Normalization::Unnormalized, ws)
    }

    /// Execute an in-place unnormalized inverse 1D `BF16` FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn inverse_with(
        &self,
        buf: &mut [ComplexBf16],
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(buf, Direction::Inverse, Normalization::Unnormalized, ws)
    }

    /// Execute an in-place `1 / N`-normalized inverse 1D `BF16` FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// See [`Self::process_with`].
    pub fn inverse_normalized_with(
        &self,
        buf: &mut [ComplexBf16],
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        self.process_with(buf, Direction::Inverse, Normalization::Normalized, ws)
    }

    /// Execute a batched in-place `BF16` FFT over contiguous slices (`data.len() == batch * N`)
    /// using `stack` with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `data.len()` is not a multiple of `self.len()`,
    /// or [`FftError::ScratchTooSmall`] if `stack` cannot satisfy [`Self::scratch_req`].
    pub fn process_batch_with_stack(
        &self,
        data: &mut [ComplexBf16],
        direction: Direction,
        normalization: Normalization,
        stack: &mut MemStack,
    ) -> Result<(), FftError> {
        let n = self.inner.len();

        if !data.len().is_multiple_of(n) {
            return Err(FftError::BatchLengthMismatch {
                stride: n,
                actual: data.len(),
            });
        }

        let req = self.scratch_req();
        if !stack.can_hold(req) {
            return Err(FftError::ScratchTooSmall {
                required_bytes: req.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }

        let (mut work, sub_stack) = stack.make_with(n, |_| Complex32::new(0.0, 0.0));
        let scale_opt = normalization.scale_factor(direction, n).map(|s| s as f32);

        for chunk in data.chunks_exact_mut(n) {
            for (dst, &src) in work.iter_mut().zip(chunk.iter()) {
                *dst = src.to_complex32();
            }

            self.inner
                .process_with_stack(&mut work[..n], direction, sub_stack)?;

            if let Some(s) = scale_opt {
                for (dst, &src) in chunk.iter_mut().zip(work.iter()) {
                    *dst = ComplexBf16::from_f32(src.re * s, src.im * s);
                }
            } else {
                for (dst, &src) in chunk.iter_mut().zip(work.iter()) {
                    *dst = ComplexBf16::from_complex32(src);
                }
            }
        }

        Ok(())
    }

    /// Execute a batched in-place `BF16` FFT reusing `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::BatchLengthMismatch`] if `data.len()` is not a multiple of `self.len()`.
    pub fn process_batch_with(
        &self,
        data: &mut [ComplexBf16],
        direction: Direction,
        normalization: Normalization,
        ws: &mut FftWorkspace,
    ) -> Result<(), FftError> {
        let stack = ws.stack_for(self.scratch_req());
        self.process_batch_with_stack(data, direction, normalization, stack)
    }

    /// Convenience allocating forward 1D `BF16` FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn forward(&self, input: &[ComplexBf16]) -> Result<Vec<ComplexBf16>, FftError> {
        let mut out = vec![ComplexBf16::ZERO; input.len()];
        out.copy_from_slice(input);

        let mut ws = FftWorkspace::new();
        self.forward_with(&mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating unnormalized inverse 1D `BF16` FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse(&self, input: &[ComplexBf16]) -> Result<Vec<ComplexBf16>, FftError> {
        let mut out = vec![ComplexBf16::ZERO; input.len()];
        out.copy_from_slice(input);

        let mut ws = FftWorkspace::new();
        self.inverse_with(&mut out, &mut ws)?;

        Ok(out)
    }

    /// Convenience allocating `1 / N`-normalized inverse 1D `BF16` FFT.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::LengthMismatch`] if `input.len() != self.len()`.
    pub fn inverse_normalized(&self, input: &[ComplexBf16]) -> Result<Vec<ComplexBf16>, FftError> {
        let mut out = vec![ComplexBf16::ZERO; input.len()];
        out.copy_from_slice(input);

        let mut ws = FftWorkspace::new();
        self.inverse_normalized_with(&mut out, &mut ws)?;

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rne_conversion_exhaustive_roundtrip_and_ties() {
        // Exact tie halfway between 1.0 (0x3F80_0000) and next bf16 (0x3F81_0000) rounds to even.
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82);

        // Signed zeros, subnormals, overflow to infinity, and NaN preservation.
        assert_eq!(f32_to_bf16_bits(0.0_f32), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0_f32), 0x8000);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8000)), 0x0000);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8001)), 0x0001);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7F7F_FFFF)), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0xFF7F_FFFF)), 0xFF80);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        assert!(Bf16::from_f32(f32::NAN).is_nan());

        // Every single 16-bit bfloat16 pattern round-trips cleanly.
        for bits in 0u16..=u16::MAX {
            let f = bf16_bits_to_f32(bits);
            let rt = f32_to_bf16_bits(f);

            if (bits & 0x7FFF) > 0x7F80 {
                assert!(Bf16::from_bits(rt).is_nan());
            } else {
                assert_eq!(rt, bits, "failed bf16 round-trip for 0x{bits:04x}");
            }
        }
    }

    #[test]
    fn bf16_fft_plan_high_dynamic_range_1e30_and_1e_neg30_no_overflow_or_nan() {
        for &scale in &[1.0_f32, 1.0e30_f32, 1.0e-30_f32] {
            for &n in &[1usize, 16, 64, 120, 256, 509] {
                let bf_plan = Bf16FftPlan::new(n).unwrap();
                let f32_plan = FftPlan::<f32>::new(n).unwrap();

                let input_bf: Vec<ComplexBf16> = (0..n)
                    .map(|i| {
                        let t = (i as f32) * 0.37 + 0.19;
                        ComplexBf16::from_f32(scale * t.cos(), scale * (t * 0.73).sin())
                    })
                    .collect();

                let input_f32: Vec<Complex32> = input_bf.iter().map(|z| z.to_complex32()).collect();
                let ref_fwd = f32_plan.forward(&input_f32).unwrap();

                let got_fwd = bf_plan.forward(&input_bf).unwrap();
                let got_rt = bf_plan.inverse_normalized(&got_fwd).unwrap();

                let mut err_fwd = 0.0_f64;
                let mut ref_norm = 0.0_f64;
                let mut err_rt = 0.0_f64;
                let mut in_norm = 0.0_f64;

                for (i, ((&g, &r), (&rt, &orig))) in got_fwd
                    .iter()
                    .zip(ref_fwd.iter())
                    .zip(got_rt.iter().zip(input_f32.iter()))
                    .enumerate()
                {
                    assert!(
                        g.is_finite(),
                        "non-finite BF16 fwd at scale={scale:e}, n={n}, i={i}"
                    );
                    assert!(
                        rt.is_finite(),
                        "non-finite BF16 rt at scale={scale:e}, n={n}, i={i}"
                    );

                    let gf = g.to_complex32();
                    let rtf = rt.to_complex32();
                    let df_re = (gf.re - r.re) as f64;
                    let df_im = (gf.im - r.im) as f64;
                    err_fwd += df_re * df_re + df_im * df_im;
                    ref_norm += (r.re as f64) * (r.re as f64) + (r.im as f64) * (r.im as f64);

                    let dr_re = (rtf.re - orig.re) as f64;
                    let dr_im = (rtf.im - orig.im) as f64;
                    err_rt += dr_re * dr_re + dr_im * dr_im;
                    in_norm +=
                        (orig.re as f64) * (orig.re as f64) + (orig.im as f64) * (orig.im as f64);
                }

                let rel_fwd = (err_fwd / ref_norm).sqrt();
                let rel_rt = (err_rt / in_norm).sqrt();

                assert!(
                    rel_fwd < 5e-3,
                    "BF16 fwd rel_err={rel_fwd:.3e} for scale={scale:e}, n={n}"
                );
                assert!(
                    rel_rt < 8e-3,
                    "BF16 rt rel_err={rel_rt:.3e} for scale={scale:e}, n={n}"
                );
            }
        }
    }
}
