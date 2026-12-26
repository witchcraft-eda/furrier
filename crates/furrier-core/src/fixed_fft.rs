//! Static zero-`alloc` `#![no_std]` stack-only fixed-size FFT and RFFT exports for embedded
//! MCU, firmware, and real-time DSP targets (`N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`).
//!
//! Every routine in this module performs **strictly zero heap allocations** and requires no
//! pre-built plan or `FftWorkspace`: lengths `N <= 128` execute zero-scratch unrolled codelets
//! directly, while `N ∈ {256, 512, 1024}` run in-place bit-reversed radix-2/4 butterflies with
//! exact per-stage trigonometric twiddles.

use core::f64::consts::TAU;

use broomstick_complex::Complex;
use broomstick_core::{Elementary, Float};

use crate::kernels::codelets::{fft_2, fft_4, fft_8, fft_16};
use crate::{Direction, FftError};

/// Supported stack-only fixed-size FFT lengths (`N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`).
pub const FIXED_FFT_LENS: [usize; 10] = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];

/// Maximum supported stack-only fixed-size FFT / RFFT length.
pub const MAX_FIXED_FFT_LEN: usize = 1024;

/// Returns `true` iff `n` is one of the supported fixed-size stack-only FFT lengths
/// (`2, 4, 8, 16, 32, 64, 128, 256, 512, 1024`).
#[must_use]
#[inline]
pub const fn is_supported_fixed_fft_len(n: usize) -> bool {
    n >= 2 && n <= MAX_FIXED_FFT_LEN && n.is_power_of_two()
}

/// Execute an in-place zero-`alloc` complex FFT on a fixed-size stack array `[Complex<F>; N]`
/// for any `N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, fft_fixed_inplace, ifft_fixed_normalized_inplace};
///
/// let mut buf = [Complex64::new(0.0, 0.0); 16];
/// buf[0] = Complex64::new(1.0, 0.0);
/// buf[3] = Complex64::new(-0.5, 0.25);
/// let orig = buf;
///
/// fft_fixed_inplace(&mut buf, Direction::Forward).unwrap();
/// ifft_fixed_normalized_inplace(&mut buf).unwrap();
///
/// for (a, b) in buf.iter().zip(orig.iter()) {
///     assert!((a.re - b.re).abs() < 1e-14 && (a.im - b.im).abs() < 1e-14);
/// }
/// ```
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `N == 0`, or [`FftError::LengthTooSmall`] /
/// [`FftError::LengthMismatch`] if `N` is not in [`FIXED_FFT_LENS`].
#[inline]
pub fn fft_fixed_inplace<F: Float, const N: usize>(
    buf: &mut [Complex<F>; N],
    direction: Direction,
) -> Result<(), FftError> {
    fft_fixed_slice_inplace(buf.as_mut_slice(), direction)
}

/// Execute an in-place zero-`alloc` normalized inverse complex FFT (`1 / N` scaling) on a
/// fixed-size stack array `[Complex<F>; N]` for any `N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`.
///
/// # Errors
///
/// Returns the same errors as [`fft_fixed_inplace`] if `N` is unsupported.
#[inline]
pub fn ifft_fixed_normalized_inplace<F: Float, const N: usize>(
    buf: &mut [Complex<F>; N],
) -> Result<(), FftError> {
    fft_fixed_slice_inplace(buf.as_mut_slice(), Direction::Inverse)?;

    let inv_n = F::from_f64(1.0 / (N as f64));
    for z in buf.iter_mut() {
        z.re *= inv_n;
        z.im *= inv_n;
    }

    Ok(())
}

/// Execute an in-place zero-`alloc` complex FFT on a mutable slice whose length is in
/// [`FIXED_FFT_LENS`] (`{2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`).
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`] if `buf.is_empty()`, or [`FftError::LengthTooSmall`] /
/// [`FftError::LengthMismatch`] if `buf.len()` is not a power of two in `2..=1024`.
pub fn fft_fixed_slice_inplace<F: Float>(
    buf: &mut [Complex<F>],
    direction: Direction,
) -> Result<(), FftError> {
    let n = buf.len();
    if n == 0 {
        return Err(FftError::ZeroLength);
    }

    if n < 2 {
        return Err(FftError::LengthTooSmall { min: 2, actual: n });
    }

    if !is_supported_fixed_fft_len(n) {
        return Err(FftError::LengthMismatch {
            expected: n.next_power_of_two().min(MAX_FIXED_FFT_LEN),
            actual: n,
        });
    }

    let inverse = direction == Direction::Inverse;

    match n {
        2 => fft_2(buf),
        4 => fft_4(buf, inverse),
        8 => fft_8(buf, inverse),
        16 => fft_16(buf, inverse),
        32 | 64 | 128 | 256 | 512 | 1024 => fft_dit_inplace_zero_alloc(buf, inverse),
        _ => unreachable!("validated by is_supported_fixed_fft_len"),
    }

    Ok(())
}

/// Execute a zero-`alloc` stack-only real-to-complex FFT (`[F; N]` -> `[Complex<F>; SPEC_LEN]`)
/// for any `N ∈ {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}` with `SPEC_LEN == N / 2 + 1`.
///
/// Packs the `N` real inputs into an `N / 2`-point complex array on the stack, executes
/// [`fft_fixed_slice_inplace`] in place with zero heap allocations, and unpacks the Hermitian
/// half-spectrum directly into `output`.
///
/// ```rust
/// use furrier_core::{Complex64, irfft_fixed_normalized, rfft_fixed};
///
/// let input = [1.0_f64, -0.5, 0.25, 0.75, -1.0, 0.5, 0.0, -0.25];
/// let mut spec = [Complex64::ZERO; 5];
/// let mut recon = [0.0_f64; 8];
///
/// rfft_fixed(&input, &mut spec).unwrap();
/// irfft_fixed_normalized(&spec, &mut recon).unwrap();
///
/// for (a, b) in recon.iter().zip(input.iter()) {
///     assert!((a - b).abs() < 1e-14);
/// }
/// ```
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`], [`FftError::LengthTooSmall`], or [`FftError::LengthMismatch`]
/// if `N` is not in [`FIXED_FFT_LENS`] or `SPEC_LEN != N / 2 + 1`.
pub fn rfft_fixed<F: Float, const N: usize, const SPEC_LEN: usize>(
    input: &[F; N],
    output: &mut [Complex<F>; SPEC_LEN],
) -> Result<(), FftError> {
    rfft_fixed_slice(input.as_slice(), output.as_mut_slice())
}

/// Execute a zero-`alloc` stack-only real-to-complex FFT on slices (`input.len() ∈ FIXED_FFT_LENS`,
/// `output.len() == input.len() / 2 + 1`).
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`], [`FftError::LengthTooSmall`], or [`FftError::LengthMismatch`]
/// on unsupported or mismatched slice lengths.
pub fn rfft_fixed_slice<F: Float>(input: &[F], output: &mut [Complex<F>]) -> Result<(), FftError> {
    let n = input.len();
    if n == 0 {
        return Err(FftError::ZeroLength);
    }

    if n < 2 {
        return Err(FftError::LengthTooSmall { min: 2, actual: n });
    }

    if !is_supported_fixed_fft_len(n) {
        return Err(FftError::LengthMismatch {
            expected: n.next_power_of_two().min(MAX_FIXED_FFT_LEN),
            actual: n,
        });
    }

    let half = n / 2;
    let spec_len = half + 1;
    if output.len() != spec_len {
        return Err(FftError::LengthMismatch {
            expected: spec_len,
            actual: output.len(),
        });
    }

    if n == 2 {
        output[0] = Complex::new(input[0] + input[1], F::ZERO);
        output[1] = Complex::new(input[0] - input[1], F::ZERO);
        return Ok(());
    }

    // Stack-allocated working array (`half <= 512` complex elements, strictly zero heap alloc!).
    let mut work = [Complex::<F>::ZERO; MAX_FIXED_FFT_LEN / 2];
    let z = &mut work[..half];

    for (k, slot) in z.iter_mut().enumerate() {
        *slot = Complex::new(input[2 * k], input[2 * k + 1]);
    }

    fft_fixed_slice_inplace(z, Direction::Forward)?;

    // Unpack Hermitian half-spectrum `0..=half`.
    let z0 = z[0];
    output[0] = Complex::new(z0.re + z0.im, F::ZERO);
    output[half] = Complex::new(z0.re - z0.im, F::ZERO);

    let half_f = F::from_f64(0.5);
    let inv_n = 1.0 / (n as f64);

    for k in 1..half {
        let a = z[k];
        let b = z[half - k].conj();

        let even = Complex::new(half_f * (a.re + b.re), half_f * (a.im + b.im));
        let odd = Complex::new(half_f * (a.im - b.im), half_f * (b.re - a.re));

        let (s, c) = Elementary::sin_cos(-TAU * (k as f64) * inv_n);
        let w = Complex::new(F::from_f64(c), F::from_f64(s));
        let rot = Complex::new(odd.re * w.re - odd.im * w.im, odd.re * w.im + odd.im * w.re);

        output[k] = Complex::new(even.re + rot.re, even.im + rot.im);
    }

    Ok(())
}

/// Execute a zero-`alloc` stack-only normalized inverse complex-to-real FFT
/// (`[Complex<F>; SPEC_LEN]` -> `[F; N]`) for any `N ∈ FIXED_FFT_LENS` with `SPEC_LEN == N / 2 + 1`.
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`], [`FftError::LengthTooSmall`], or [`FftError::LengthMismatch`]
/// if `N` is unsupported or `SPEC_LEN != N / 2 + 1`.
pub fn irfft_fixed_normalized<F: Float, const N: usize, const SPEC_LEN: usize>(
    spectrum: &[Complex<F>; SPEC_LEN],
    output: &mut [F; N],
) -> Result<(), FftError> {
    irfft_fixed_normalized_slice(spectrum.as_slice(), output.as_mut_slice())
}

/// Execute a zero-`alloc` stack-only normalized inverse complex-to-real FFT on slices
/// (`output.len() ∈ FIXED_FFT_LENS`, `spectrum.len() == output.len() / 2 + 1`).
///
/// # Errors
///
/// Returns [`FftError::ZeroLength`], [`FftError::LengthTooSmall`], or [`FftError::LengthMismatch`]
/// on unsupported or mismatched slice lengths.
pub fn irfft_fixed_normalized_slice<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
) -> Result<(), FftError> {
    let n = output.len();
    if n == 0 {
        return Err(FftError::ZeroLength);
    }

    if n < 2 {
        return Err(FftError::LengthTooSmall { min: 2, actual: n });
    }

    if !is_supported_fixed_fft_len(n) {
        return Err(FftError::LengthMismatch {
            expected: n.next_power_of_two().min(MAX_FIXED_FFT_LEN),
            actual: n,
        });
    }

    let half = n / 2;
    let spec_len = half + 1;
    if spectrum.len() != spec_len {
        return Err(FftError::LengthMismatch {
            expected: spec_len,
            actual: spectrum.len(),
        });
    }

    if n == 2 {
        let half_f = F::from_f64(0.5);
        output[0] = (spectrum[0].re + spectrum[1].re) * half_f;
        output[1] = (spectrum[0].re - spectrum[1].re) * half_f;
        return Ok(());
    }

    let mut work = [Complex::<F>::ZERO; MAX_FIXED_FFT_LEN / 2];
    let z = &mut work[..half];

    let dc = spectrum[0].re;
    let nyq = spectrum[half].re;
    z[0] = Complex::new(dc + nyq, dc - nyq);

    let inv_n_f64 = 1.0 / (n as f64);

    for k in 1..half {
        let a = spectrum[k];
        let b = spectrum[half - k].conj();

        let sum = Complex::new(a.re + b.re, a.im + b.im);
        let diff = Complex::new(a.re - b.re, a.im - b.im);

        let (s, c) = Elementary::sin_cos(TAU * (k as f64) * inv_n_f64);
        let w_inv = Complex::new(F::from_f64(c), F::from_f64(s));
        let rot = Complex::new(
            diff.re * w_inv.re - diff.im * w_inv.im,
            diff.re * w_inv.im + diff.im * w_inv.re,
        );

        z[k] = Complex::new(sum.re - rot.im, sum.im + rot.re);
    }

    fft_fixed_slice_inplace(z, Direction::Inverse)?;

    let scale = F::from_f64(inv_n_f64);
    for (k, &zk) in z.iter().enumerate() {
        output[2 * k] = zk.re * scale;
        output[2 * k + 1] = zk.im * scale;
    }

    Ok(())
}

/// In-place bit-reversed decimation-in-time radix-2 Cooley–Tukey FFT with zero heap allocations
/// and exact `Elementary::sin_cos` twiddles (`N ∈ {256, 512, 1024}`).
fn fft_dit_inplace_zero_alloc<F: Float>(buf: &mut [Complex<F>], inverse: bool) {
    let n = buf.len();
    let log2_n = n.trailing_zeros();

    // Bit-reversal permutation in place.
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log2_n);
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { TAU } else { -TAU };

    // Iterative DIT stages (`len = 2, 4, ..., n`).
    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        let inv_step = sign / (step as f64);

        for j in 0..half {
            let (s, c) = Elementary::sin_cos((j as f64) * inv_step);
            let w_re = F::from_f64(c);
            let w_im = F::from_f64(s);

            let mut base = j;
            while base < n {
                let u = buf[base];
                let t_in = buf[base + half];

                let v_re = t_in.re * w_re - t_in.im * w_im;
                let v_im = t_in.re * w_im + t_in.im * w_re;

                buf[base] = Complex::new(u.re + v_re, u.im + v_im);
                buf[base + half] = Complex::new(u.re - v_re, u.im - v_im);

                base += step;
            }
        }

        half = step;
    }
}
