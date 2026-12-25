//! FFT-accelerated 1D/2D linear convolution, reusable overlap-add [`FftConvolver`],
//! real/complex cross- and autocorrelation, and analytic-signal Hilbert transform.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::{MemBuffer, MemStack, StackReq};
use furrier_core::{FftPlan, FftWorkspace, RfftPlan, RfftPlan2D, next_fast_len};

use crate::{SpectralError, check_stack};

/// Output slicing convention for linear convolution and correlation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ConvolveMode {
    /// Full linear convolution of length `a.len() + b.len() - 1`.
    #[default]
    Full,
    /// Centered slice of length `a.len()`, matching `scipy.signal.fftconvolve(..., mode="same")`.
    Same,
    /// Elements computed without zero-padding boundary effects: length
    /// `max(a.len(), b.len()) - min(a.len(), b.len()) + 1`.
    Valid,
}

#[inline]
fn mode_range(na: usize, nb: usize, mode: ConvolveMode) -> (usize, usize) {
    let full = na + nb - 1;

    match mode {
        ConvolveMode::Full => (0, full),
        ConvolveMode::Same => {
            let start = (nb - 1) / 2;
            (start, start + na)
        }
        ConvolveMode::Valid => {
            let min_len = na.min(nb);
            let max_len = na.max(nb);
            let start = min_len - 1;
            let len = max_len - min_len + 1;
            (start, start + len)
        }
    }
}

#[inline]
fn checked_fast_conv_len(min_len: usize) -> Result<usize, SpectralError> {
    let fast = next_fast_len(min_len);
    if fast < min_len || fast == usize::MAX {
        return Err(SpectralError::InvalidParameter {
            message: "convolution FFT length overflow".into(),
        });
    }

    Ok(fast)
}

/// Reusable real FIR overlap-add convolver pre-transforming the filter kernel once.
///
/// Amortizes both the `RfftPlan` construction and the kernel FFT across repeated calls
/// to [`Self::convolve`] or zero-allocation [`Self::convolve_full_into_with_stack`].
#[derive(Clone, Debug)]
pub struct FftConvolver<F: Float> {
    kernel_len: usize,
    block_len: usize,
    fft_len: usize,
    rfft: RfftPlan<F>,
    kernel_spec: Vec<Complex<F>>,
}

impl<F: Float> FftConvolver<F> {
    /// Precompute an overlap-add convolver for real FIR `kernel`.
    ///
    /// Pass `block_len = None` to pick a balanced 7-smooth block size automatically.
    ///
    /// # Errors
    ///
    /// Rejects an empty `kernel` or `block_len == Some(0)`.
    pub fn new(kernel: &[F], block_len: Option<usize>) -> Result<Self, SpectralError> {
        if kernel.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "FftConvolver kernel must be non-empty".into(),
            });
        }

        let m = kernel.len();
        let step = match block_len {
            Some(0) => {
                return Err(SpectralError::InvalidParameter {
                    message: "overlap-add block_len must be at least 1".into(),
                });
            }
            Some(b) => b,
            None => {
                let target_fft = (4 * m).clamp(64, 4096).max(m.saturating_mul(2));
                let fast = checked_fast_conv_len(target_fft)?;
                fast.saturating_sub(m - 1).max(1)
            }
        };

        let min_fft = step
            .checked_add(m)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "overlap-add block overflow".into(),
            })?;
        let fft_len = checked_fast_conv_len(min_fft)?;
        let rfft = RfftPlan::<F>::new(fft_len)?;
        let spec_len = rfft.spectrum_len();

        let mut work = vec![F::ZERO; fft_len];
        work[..m].copy_from_slice(kernel);
        let mut kernel_spec = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
        let mut mem = MemBuffer::new(rfft.forward_scratch_req());
        rfft.forward_with_stack(&work, &mut kernel_spec, MemStack::new(&mut mem))?;

        Ok(Self {
            kernel_len: m,
            block_len: step,
            fft_len,
            rfft,
            kernel_spec,
        })
    }

    /// Length of the pre-transformed FIR kernel.
    #[must_use]
    #[inline]
    pub fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Processing block length per overlap-add step.
    #[must_use]
    #[inline]
    pub fn block_len(&self) -> usize {
        self.block_len
    }

    /// Underlying real FFT length.
    #[must_use]
    #[inline]
    pub fn fft_len(&self) -> usize {
        self.fft_len
    }

    /// Scratch requirement for [`Self::convolve_full_into_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        StackReq::new::<F>(self.fft_len)
            .and(StackReq::new::<Complex<F>>(self.rfft.spectrum_len()))
            .and(
                self.rfft
                    .forward_scratch_req()
                    .or(self.rfft.inverse_scratch_req()),
            )
    }

    /// Convolve `signal` with the pre-transformed kernel, writing the full linear convolution
    /// of length `signal.len() + kernel_len - 1` into `out` with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or the output length
    /// overflows, [`SpectralError::LengthMismatch`] if
    /// `out.len() != signal.len() + self.kernel_len() - 1`, or [`SpectralError::Fft`] if `stack`
    /// is smaller than [`Self::scratch_req`] (`FftError::ScratchTooSmall`) or an underlying FFT
    /// fails.
    pub fn convolve_full_into_with_stack(
        &self,
        signal: &[F],
        out: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "FftConvolver input signal must be non-empty".into(),
            });
        }

        let n = signal.len();
        let m = self.kernel_len;
        let full_len = n
            .checked_add(m)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "convolution length overflow".into(),
            })?;

        if out.len() != full_len {
            return Err(SpectralError::LengthMismatch {
                expected: full_len,
                actual: out.len(),
            });
        }

        check_stack(stack, self.scratch_req())?;

        let spec_len = self.rfft.spectrum_len();
        let (mut work_time, rest) = stack.make_with(self.fft_len, |_| F::ZERO);
        let (mut block_spec, fft_stack) =
            rest.make_with(spec_len, |_| Complex::new(F::ZERO, F::ZERO));

        out.fill(F::ZERO);
        let mut offset = 0usize;

        while offset < n {
            let len = self.block_len.min(n - offset);
            work_time[..len].copy_from_slice(&signal[offset..offset + len]);
            work_time[len..].fill(F::ZERO);

            self.rfft
                .forward_with_stack(&work_time, &mut block_spec, fft_stack)?;

            for (sb, &sk) in block_spec.iter_mut().zip(self.kernel_spec.iter()) {
                *sb = Complex::new(
                    sb.re.mul_add(sk.re, -(sb.im * sk.im)),
                    sb.re.mul_add(sk.im, sb.im * sk.re),
                );
            }

            self.rfft
                .inverse_normalized_with_stack(&block_spec, &mut work_time, fft_stack)?;

            let write_len = (len + m - 1).min(full_len - offset);
            for (dst, &val) in out[offset..offset + write_len]
                .iter_mut()
                .zip(work_time[..write_len].iter())
            {
                *dst += val;
            }

            offset += len;
        }

        Ok(())
    }

    /// Convolve `signal` into `out` (length `signal.len() + kernel_len - 1`) reusing a growable
    /// [`FftWorkspace`] with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or the output length
    /// overflows, [`SpectralError::LengthMismatch`] if
    /// `out.len() != signal.len() + self.kernel_len() - 1`, or [`SpectralError::Fft`] if an
    /// underlying FFT fails.
    #[inline]
    pub fn convolve_full_into_with(
        &self,
        signal: &[F],
        out: &mut [F],
        workspace: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let stack = workspace.stack_for(self.scratch_req());
        self.convolve_full_into_with_stack(signal, out, stack)
    }

    /// Convolve `signal` with the pre-transformed kernel under `mode`.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or the full convolution
    /// length overflows, or [`SpectralError::Fft`] if an underlying FFT fails.
    pub fn convolve(&self, signal: &[F], mode: ConvolveMode) -> Result<Vec<F>, SpectralError> {
        if signal.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "FftConvolver input signal must be non-empty".into(),
            });
        }

        let full_len = signal
            .len()
            .checked_add(self.kernel_len)
            .and_then(|v| v.checked_sub(1))
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "convolution length overflow".into(),
            })?;

        let mut full = vec![F::ZERO; full_len];
        let mut mem = MemBuffer::new(self.scratch_req());
        self.convolve_full_into_with_stack(signal, &mut full, MemStack::new(&mut mem))?;

        let (start, end) = mode_range(signal.len(), self.kernel_len, mode);
        if start == 0 && end == full_len {
            Ok(full)
        } else {
            Ok(full[start..end].to_vec())
        }
    }
}

/// Linear convolution of two real sequences via 7-smooth real FFTs (`RfftPlan`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if either input is empty.
pub fn convolve_fft<F: Float>(
    a: &[F],
    b: &[F],
    mode: ConvolveMode,
) -> Result<Vec<F>, SpectralError> {
    if a.is_empty() || b.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "convolve_fft inputs must be non-empty".into(),
        });
    }

    let full_len = a
        .len()
        .checked_add(b.len())
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "convolution length overflow".into(),
        })?;
    let fft_len = checked_fast_conv_len(full_len)?;
    let rfft = RfftPlan::<F>::new(fft_len)?;
    let spec_len = rfft.spectrum_len();

    let mut pad_a = vec![F::ZERO; fft_len];
    pad_a[..a.len()].copy_from_slice(a);
    let mut pad_b = vec![F::ZERO; fft_len];
    pad_b[..b.len()].copy_from_slice(b);

    let mut spec_a = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let mut spec_b = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let req = rfft.forward_scratch_req().or(rfft.inverse_scratch_req());
    let mut mem = MemBuffer::new(req);

    rfft.forward_with_stack(&pad_a, &mut spec_a, MemStack::new(&mut mem))?;
    rfft.forward_with_stack(&pad_b, &mut spec_b, MemStack::new(&mut mem))?;

    for (sa, &sb) in spec_a.iter_mut().zip(spec_b.iter()) {
        *sa = Complex::new(
            sa.re.mul_add(sb.re, -(sa.im * sb.im)),
            sa.re.mul_add(sb.im, sa.im * sb.re),
        );
    }

    rfft.inverse_normalized_with_stack(&spec_a, &mut pad_a, MemStack::new(&mut mem))?;

    let (start, end) = mode_range(a.len(), b.len(), mode);
    Ok(pad_a[start..end].to_vec())
}

/// Linear convolution of two complex sequences via 7-smooth complex FFTs (`FftPlan`).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if either input is empty.
pub fn convolve_fft_complex<F: Float>(
    a: &[Complex<F>],
    b: &[Complex<F>],
    mode: ConvolveMode,
) -> Result<Vec<Complex<F>>, SpectralError> {
    if a.is_empty() || b.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "convolve_fft_complex inputs must be non-empty".into(),
        });
    }

    let full_len = a
        .len()
        .checked_add(b.len())
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "convolution length overflow".into(),
        })?;
    let fft_len = checked_fast_conv_len(full_len)?;
    let fft = FftPlan::<F>::new(fft_len)?;

    let mut buf_a = vec![Complex::new(F::ZERO, F::ZERO); fft_len];
    buf_a[..a.len()].copy_from_slice(a);
    let mut buf_b = vec![Complex::new(F::ZERO, F::ZERO); fft_len];
    buf_b[..b.len()].copy_from_slice(b);

    let mut mem = MemBuffer::new(fft.scratch_req());
    fft.forward_with_stack(&mut buf_a, MemStack::new(&mut mem))?;
    fft.forward_with_stack(&mut buf_b, MemStack::new(&mut mem))?;

    for (sa, &sb) in buf_a.iter_mut().zip(buf_b.iter()) {
        *sa = Complex::new(
            sa.re.mul_add(sb.re, -(sa.im * sb.im)),
            sa.re.mul_add(sb.im, sa.im * sb.re),
        );
    }

    fft.inverse_normalized_with_stack(&mut buf_a, MemStack::new(&mut mem))?;

    let (start, end) = mode_range(a.len(), b.len(), mode);
    Ok(buf_a[start..end].to_vec())
}

/// 2D linear convolution of two row-major real arrays `a` (`a_shape = (ar, ac)`) and `b`
/// (`b_shape = (br, bc)`) via 7-smooth 2D real FFTs (`RfftPlan2D`).
///
/// Returns `(output, (out_rows, out_cols))` in row-major order.
///
/// # Errors
///
/// Rejects zero dimensions or mismatched slice lengths.
pub fn convolve_fft_2d<F: Float>(
    a: &[F],
    a_shape: (usize, usize),
    b: &[F],
    b_shape: (usize, usize),
    mode: ConvolveMode,
) -> Result<(Vec<F>, (usize, usize)), SpectralError> {
    let (ar, ac) = a_shape;
    let (br, bc) = b_shape;
    if ar == 0 || ac == 0 || br == 0 || bc == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "convolve_fft_2d dimensions must be non-zero".into(),
        });
    }

    let a_len = ar
        .checked_mul(ac)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D convolution input A size overflow".into(),
        })?;
    let b_len = br
        .checked_mul(bc)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D convolution input B size overflow".into(),
        })?;

    if a.len() != a_len {
        return Err(SpectralError::LengthMismatch {
            expected: a_len,
            actual: a.len(),
        });
    }

    if b.len() != b_len {
        return Err(SpectralError::LengthMismatch {
            expected: b_len,
            actual: b.len(),
        });
    }

    let full_r = ar
        .checked_add(br)
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D convolution row length overflow".into(),
        })?;
    let full_c = ac
        .checked_add(bc)
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D convolution column length overflow".into(),
        })?;
    let fft_r = checked_fast_conv_len(full_r)?;
    let fft_c = checked_fast_conv_len(full_c)?;

    let rfft2d = RfftPlan2D::<F>::new(fft_r, fft_c)?;
    let total = fft_r
        .checked_mul(fft_c)
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "2D convolution FFT grid overflow".into(),
        })?;

    let mut pad_a = vec![F::ZERO; total];
    for r in 0..ar {
        pad_a[r * fft_c..r * fft_c + ac].copy_from_slice(&a[r * ac..(r + 1) * ac]);
    }

    let mut pad_b = vec![F::ZERO; total];
    for r in 0..br {
        pad_b[r * fft_c..r * fft_c + bc].copy_from_slice(&b[r * bc..(r + 1) * bc]);
    }

    let (sr, sc) = rfft2d.spectrum_shape();
    let spec_len = sr * sc;
    let mut spec_a = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let mut spec_b = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let req = rfft2d
        .forward_scratch_req()
        .or(rfft2d.inverse_scratch_req());
    let mut mem = MemBuffer::new(req);

    rfft2d.forward_with_stack(&pad_a, &mut spec_a, MemStack::new(&mut mem))?;
    rfft2d.forward_with_stack(&pad_b, &mut spec_b, MemStack::new(&mut mem))?;

    for (sa, &sb) in spec_a.iter_mut().zip(spec_b.iter()) {
        *sa = Complex::new(
            sa.re.mul_add(sb.re, -(sa.im * sb.im)),
            sa.re.mul_add(sb.im, sa.im * sb.re),
        );
    }

    rfft2d.inverse_normalized_with_stack(&spec_a, &mut pad_a, MemStack::new(&mut mem))?;

    let (r_start, r_end) = mode_range(ar, br, mode);
    let (c_start, c_end) = mode_range(ac, bc, mode);
    let out_r = r_end - r_start;
    let out_c = c_end - c_start;
    let mut out = Vec::with_capacity(out_r * out_c);

    for r in r_start..r_end {
        let row_off = r * fft_c;
        out.extend_from_slice(&pad_a[row_off + c_start..row_off + c_end]);
    }

    Ok((out, (out_r, out_c)))
}

/// Overlap-add linear convolution of a long real `signal` with a real FIR `kernel`.
///
/// Uses a single pre-transformed kernel spectrum and a fixed-size 7-smooth FFT block,
/// avoiding allocating a full-signal FFT buffer when `signal.len() >> kernel.len()`.
/// Pass `block_len = None` to select a balanced block size automatically.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` or `kernel` is empty,
/// or if `block_len` is `Some(0)`.
pub fn convolve_overlap_add<F: Float>(
    signal: &[F],
    kernel: &[F],
    block_len: Option<usize>,
    mode: ConvolveMode,
) -> Result<Vec<F>, SpectralError> {
    if signal.is_empty() || kernel.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "convolve_overlap_add inputs must be non-empty".into(),
        });
    }

    let convolver = FftConvolver::new(kernel, block_len)?;
    if signal.len() <= convolver.block_len() {
        return convolve_fft(signal, kernel, mode);
    }

    convolver.convolve(signal, mode)
}

/// Cross-correlation of two real sequences via FFT: `(a ★ b)[k] = sum_n a[n] * b[n - k]`
/// (aligned so zero lag sits at index `b.len() - 1` in [`ConvolveMode::Full`]).
///
/// Equivalent to `convolve_fft(a, reversed(b), mode)`.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if either input is empty.
pub fn correlate_fft<F: Float>(
    a: &[F],
    b: &[F],
    mode: ConvolveMode,
) -> Result<Vec<F>, SpectralError> {
    if a.is_empty() || b.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "correlate_fft inputs must be non-empty".into(),
        });
    }

    let b_rev: Vec<F> = b.iter().rev().copied().collect();
    convolve_fft(a, &b_rev, mode)
}

/// Cross-correlation of two complex sequences via FFT:
/// `(a ★ b)[k] = sum_n a[n] * conj(b[n - k])`
/// (aligned so zero lag sits at index `b.len() - 1` in [`ConvolveMode::Full`]).
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if either input is empty.
pub fn correlate_fft_complex<F: Float>(
    a: &[Complex<F>],
    b: &[Complex<F>],
    mode: ConvolveMode,
) -> Result<Vec<Complex<F>>, SpectralError> {
    if a.is_empty() || b.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "correlate_fft_complex inputs must be non-empty".into(),
        });
    }

    let b_rev_conj: Vec<Complex<F>> = b.iter().rev().map(|z| Complex::new(z.re, -z.im)).collect();
    convolve_fft_complex(a, &b_rev_conj, mode)
}

/// Linear autocorrelation of a real sequence via a single forward/inverse real FFT pair.
///
/// Produces the exact same output as `correlate_fft(signal, signal, mode)` while halving
/// the number of forward FFTs (`|X[k]|^2`). Zero lag sits at index `signal.len() - 1`
/// in [`ConvolveMode::Full`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty.
pub fn autocorrelate_fft<F: Float>(
    signal: &[F],
    mode: ConvolveMode,
) -> Result<Vec<F>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "autocorrelate_fft input must be non-empty".into(),
        });
    }

    let n = signal.len();
    let full_len = n
        .checked_mul(2)
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "autocorrelation length overflow".into(),
        })?;
    let fft_len = checked_fast_conv_len(full_len)?;
    let rfft = RfftPlan::<F>::new(fft_len)?;
    let spec_len = rfft.spectrum_len();

    let mut padded = vec![F::ZERO; fft_len];
    padded[..n].copy_from_slice(signal);

    let mut spec = vec![Complex::new(F::ZERO, F::ZERO); spec_len];
    let req = rfft.forward_scratch_req().or(rfft.inverse_scratch_req());
    let mut mem = MemBuffer::new(req);

    rfft.forward_with_stack(&padded, &mut spec, MemStack::new(&mut mem))?;

    for z in &mut spec {
        let p = z.re.mul_add(z.re, z.im * z.im);
        *z = Complex::new(p, F::ZERO);
    }

    rfft.inverse_normalized_with_stack(&spec, &mut padded, MemStack::new(&mut mem))?;

    let mut full = vec![F::ZERO; full_len];
    full[n - 1] = padded[0];

    for lag in 1..n {
        let r = padded[lag];
        full[n - 1 + lag] = r;
        full[n - 1 - lag] = r;
    }

    let (start, end) = mode_range(n, n, mode);
    Ok(full[start..end].to_vec())
}

/// Linear autocorrelation of a complex sequence via a single forward/inverse complex FFT pair.
///
/// Produces the exact same Hermitian-symmetric output as
/// `correlate_fft_complex(signal, signal, mode)` (`R[-lag] = conj(R[lag])`), with zero lag at
/// index `signal.len() - 1` in [`ConvolveMode::Full`].
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty.
pub fn autocorrelate_fft_complex<F: Float>(
    signal: &[Complex<F>],
    mode: ConvolveMode,
) -> Result<Vec<Complex<F>>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "autocorrelate_fft_complex input must be non-empty".into(),
        });
    }

    let n = signal.len();
    let full_len = n
        .checked_mul(2)
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| SpectralError::InvalidParameter {
            message: "autocorrelation length overflow".into(),
        })?;
    let fft_len = checked_fast_conv_len(full_len)?;
    let fft = FftPlan::<F>::new(fft_len)?;

    let mut buf = vec![Complex::new(F::ZERO, F::ZERO); fft_len];
    buf[..n].copy_from_slice(signal);
    let mut mem = MemBuffer::new(fft.scratch_req());

    fft.forward_with_stack(&mut buf, MemStack::new(&mut mem))?;

    for z in &mut buf {
        let p = z.re.mul_add(z.re, z.im * z.im);
        *z = Complex::new(p, F::ZERO);
    }

    fft.inverse_normalized_with_stack(&mut buf, MemStack::new(&mut mem))?;

    let mut full = vec![Complex::new(F::ZERO, F::ZERO); full_len];
    full[n - 1] = buf[0];

    for lag in 1..n {
        full[n - 1 + lag] = buf[lag];
        full[n - 1 - lag] = buf[fft_len - lag];
    }

    let (start, end) = mode_range(n, n, mode);
    Ok(full[start..end].to_vec())
}

/// Compute the discrete-time analytic signal `x_a[n] = x[n] + i * H{x}[n]` of length `nfft`
/// (zero-padding `signal` to `nfft`) using Marple's frequency-domain Hilbert transform,
/// matching `scipy.signal.hilbert(signal, N=nfft)`.
///
/// Uses [`RfftPlan`] for the forward transform of the real input and [`FftPlan`] for the
/// analytic inverse transform.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty or `nfft < signal.len()`.
pub fn hilbert_padded<F: Float>(
    signal: &[F],
    nfft: usize,
) -> Result<Vec<Complex<F>>, SpectralError> {
    if signal.is_empty() {
        return Err(SpectralError::InvalidParameter {
            message: "hilbert input must be non-empty".into(),
        });
    }

    if nfft < signal.len() {
        return Err(SpectralError::InvalidParameter {
            message: format!(
                "hilbert nfft ({nfft}) must be >= signal.len() ({})",
                signal.len()
            ),
        });
    }

    let rfft = RfftPlan::<F>::new(nfft)?;
    let fft = FftPlan::<F>::new(nfft)?;
    let spec_len = rfft.spectrum_len();
    let req = rfft.forward_scratch_req().or(fft.scratch_req());
    let mut mem = MemBuffer::new(req);

    let mut buf = vec![Complex::new(F::ZERO, F::ZERO); nfft];

    if nfft == signal.len() {
        rfft.forward_with_stack(signal, &mut buf[..spec_len], MemStack::new(&mut mem))?;
    } else {
        let mut padded = vec![F::ZERO; nfft];
        padded[..signal.len()].copy_from_slice(signal);
        rfft.forward_with_stack(&padded, &mut buf[..spec_len], MemStack::new(&mut mem))?;
    }

    let two = F::from_f64(2.0);
    let pos_end = if nfft.is_multiple_of(2) {
        nfft / 2
    } else {
        nfft.div_ceil(2)
    };

    for slot in &mut buf[1..pos_end] {
        *slot = Complex::new(slot.re * two, slot.im * two);
    }

    // Negative-frequency bins `spec_len..nfft` are already zeroed.
    fft.inverse_normalized_with_stack(&mut buf, MemStack::new(&mut mem))?;

    Ok(buf)
}

/// Compute the discrete-time analytic signal `x_a[n] = x[n] + i * H{x}[n]` using
/// Marple's frequency-domain Hilbert transform (matching `scipy.signal.hilbert`).
///
/// The real part of the returned complex sequence equals `signal`, its imaginary part is
/// the Hilbert transform `H{x}`, its magnitude `z.abs()` is the instantaneous envelope,
/// and its unwrapped angle is the instantaneous phase.
///
/// # Errors
///
/// Returns [`SpectralError::InvalidParameter`] if `signal` is empty.
pub fn hilbert<F: Float>(signal: &[F]) -> Result<Vec<Complex<F>>, SpectralError> {
    hilbert_padded(signal, signal.len())
}
