//! Runtime-dispatched AVX-512F small C2C and RFFT/IRFFT codelet entrypoints.

use core::any::TypeId;
use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

use super::super::simd::avx512f_available;
use super::rfft_fuse::{
    rfft_forward_32_f32_fused, rfft_forward_32_f64_fused, rfft_forward_64_f32_fused,
    rfft_forward_64_f64_fused, rfft_forward_128_f32_fused, rfft_forward_128_f64_fused,
    rfft_forward_256_f32_fused, rfft_forward_256_f64_fused,
};
use super::{
    backend_aos_f32, backend_aos_f64, fft_9_f32_raw, fft_9_f64_raw, fft_12_f32_raw, fft_12_f64_raw,
    fft_15_f32_raw, fft_15_f64_raw, fft_16_f32_raw, fft_16_f64_raw, fft_32_f32_raw, fft_32_f64_raw,
    fft_64_f32_raw, fft_64_f64_raw, fft_128_f32_raw, fft_128_f64_raw, fft_256_f32_raw,
    fft_256_f64_raw, fft_prime_batch_f32_raw, fft_prime_batch_f64_raw,
};

#[inline]
pub(crate) fn try_fft_16<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 16`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            fft_16_f64_raw(p, p, inverse);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 16`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            fft_16_f32_raw(p, p, inverse);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_fft_32<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 24],
    inverse: bool,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 32`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 24]>());
            fft_32_f64_raw(p, p, tw, inverse);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 32`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 24]>());
            fft_32_f32_raw(p, p, tw, inverse);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_fft_64<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 56],
    inverse: bool,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 64`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 56]>());
            fft_64_f64_raw(p, p, tw, inverse);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 64`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 56]>());
            fft_64_f32_raw(p, p, tw, inverse);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_fft_128<F: Float>(
    buf: &mut [Complex<F>],
    twiddles: &[Complex<F>; 112],
    inverse: bool,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 128`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f64>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f64>; 112]>());
            fft_128_f64_raw(p, p, tw, inverse);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 128`.
        unsafe {
            let p = buf.as_mut_ptr().cast::<Complex<f32>>();
            let tw = &*(twiddles.as_ptr().cast::<[Complex<f32>; 112]>());
            fft_128_f32_raw(p, p, tw, inverse);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_forward_32<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    const {
        assert!(core::mem::size_of::<Complex<f64>>() == 2 * core::mem::size_of::<f64>());
        assert!(core::mem::align_of::<Complex<f64>>() == core::mem::align_of::<f64>());
        assert!(core::mem::size_of::<Complex<f32>>() == 2 * core::mem::size_of::<f32>());
        assert!(core::mem::align_of::<Complex<f32>>() == core::mem::align_of::<f32>());
    }

    if !avx512f_available() {
        return false;
    }

    assert!(input.len() >= 32 && output.len() >= 17 && twiddles_fwd.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `Complex<f64>` has identical alignment to `f64` and `2*size_of::<f64>()`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 16);

            rfft_forward_32_f64_fused(src, out, tw);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 16);

            rfft_forward_32_f32_fused(src, out, tw);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_irfft_inverse_32<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(spectrum.len() >= 17 && output.len() >= 32 && twiddles_fwd.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `Complex<f64>` matches `[f64; 2]` layout & alignment.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 16);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                16,
            );

            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_16_f64_raw(p, p, true);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 16);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                16,
            );

            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_16_f32_raw(p, p, true);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_forward_64<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(input.len() >= 64 && output.len() >= 33 && twiddles_fwd.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f64>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 32);

            rfft_forward_64_f64_fused(src, out, t32, tw);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f32>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 32);

            rfft_forward_64_f32_fused(src, out, t32, tw);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_irfft_inverse_64<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(spectrum.len() >= 33 && output.len() >= 64 && twiddles_fwd.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f64>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 32);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                32,
            );

            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_32_f64_raw(p, p, t32, true);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 33);
            let t32 = &*(tw32.as_ptr().cast::<[Complex<f32>; 24]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 32);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                32,
            );

            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_32_f32_raw(p, p, t32, true);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_forward_128<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(input.len() >= 128 && output.len() >= 65 && twiddles_fwd.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f64>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 64);

            rfft_forward_128_f64_fused(src, out, t64, tw);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f32>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 64);

            rfft_forward_128_f32_fused(src, out, t64, tw);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_irfft_inverse_128<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(spectrum.len() >= 65 && output.len() >= 128 && twiddles_fwd.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f64>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 64);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                64,
            );

            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_64_f64_raw(p, p, t64, true);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 65);
            let t64 = &*(tw64.as_ptr().cast::<[Complex<f32>; 56]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 64);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                64,
            );

            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_64_f32_raw(p, p, t64, true);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_rfft_forward_256<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(input.len() >= 256 && output.len() >= 129 && twiddles_fwd.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f64>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f64>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 128);

            rfft_forward_256_f64_fused(src, out, t128, tw);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let src = input.as_ptr().cast::<Complex<f32>>();
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f32>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 128);

            rfft_forward_256_f32_fused(src, out, t128, tw);
        }

        return true;
    }

    false
}

#[inline]
pub(crate) fn try_irfft_inverse_256<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(spectrum.len() >= 129 && output.len() >= 256 && twiddles_fwd.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f64>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 128);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f64>>>(),
                128,
            );

            backend_aos_f64::rfft_pack_even(spec, tw, out_u, scale.map(Float::to_f64));
            let p = output.as_mut_ptr().cast::<Complex<f64>>();
            fft_128_f64_raw(p, p, t128, true);
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified.
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 129);
            let t128 = &*(tw128.as_ptr().cast::<[Complex<f32>; 112]>());
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 128);
            let out_u = core::slice::from_raw_parts_mut(
                output.as_mut_ptr().cast::<MaybeUninit<Complex<f32>>>(),
                128,
            );

            backend_aos_f32::rfft_pack_even(spec, tw, out_u, scale.map(|s| s.to_f64() as f32));
            let p = output.as_mut_ptr().cast::<Complex<f32>>();
            fft_128_f32_raw(p, p, t128, true);
        }

        return true;
    }

    false
}

/// Dispatch two-stage radix-16x16 `N = 256` ZMM codelet (`input == None` executes in place).
#[inline]
pub(crate) fn try_fft_256<F: Float>(
    input: Option<&[Complex<F>]>,
    dst: &mut [Complex<F>],
    tw_re: &[F],
    tw_im: &[F],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(dst.len() >= 256 && tw_re.len() >= 256 && tw_im.len() >= 256);

    if let Some(src) = input {
        assert!(src.len() >= 256);
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, and lengths >= 256 checked above.
        unsafe {
            let sp = input
                .map_or(dst.as_ptr(), |s| s.as_ptr())
                .cast::<Complex<f64>>();
            let dp = dst.as_mut_ptr().cast::<Complex<f64>>();
            fft_256_f64_raw(
                sp,
                dp,
                tw_re.as_ptr().cast::<f64>(),
                tw_im.as_ptr().cast::<f64>(),
                inverse,
                scale.map(Float::to_f64),
            );
        }

        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, and lengths >= 256 checked above.
        unsafe {
            let sp = input
                .map_or(dst.as_ptr(), |s| s.as_ptr())
                .cast::<Complex<f32>>();
            let dp = dst.as_mut_ptr().cast::<Complex<f32>>();
            fft_256_f32_raw(
                sp,
                dp,
                tw_re.as_ptr().cast::<f32>(),
                tw_im.as_ptr().cast::<f32>(),
                inverse,
                scale.map(|s| s.to_f64() as f32),
            );
        }

        return true;
    }

    false
}

/// Dispatch zero-scratch AVX-512F `N = 9` (`3x3` Cooley-Tukey) ZMM codelet.
#[inline]
pub(crate) fn try_fft_9<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 9);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 9`.
        unsafe { fft_9_f64_raw(buf.as_mut_ptr().cast::<Complex<f64>>(), inverse) };
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 9`.
        unsafe { fft_9_f32_raw(buf.as_mut_ptr().cast::<Complex<f32>>(), inverse) };
        return true;
    }

    false
}

/// Dispatch zero-twiddle AVX-512F `N = 12` (`3x4` Good-Thomas PFA) ZMM codelet.
#[inline]
pub(crate) fn try_fft_12<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 12);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 12`.
        unsafe { fft_12_f64_raw(buf.as_mut_ptr().cast::<Complex<f64>>(), inverse) };
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 12`.
        unsafe { fft_12_f32_raw(buf.as_mut_ptr().cast::<Complex<f32>>(), inverse) };
        return true;
    }

    false
}

/// Dispatch zero-twiddle AVX-512F `N = 15` (`3x5` Good-Thomas PFA) ZMM codelet.
#[inline]
pub(crate) fn try_fft_15<F: Float>(buf: &mut [Complex<F>], inverse: bool) -> bool {
    if !avx512f_available() {
        return false;
    }

    assert!(buf.len() >= 15);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= 15`.
        unsafe { fft_15_f64_raw(buf.as_mut_ptr().cast::<Complex<f64>>(), inverse) };
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= 15`.
        unsafe { fft_15_f32_raw(buf.as_mut_ptr().cast::<Complex<f32>>(), inverse) };
        return true;
    }

    false
}

/// Dispatch 4-wide (`f64`) / 8-wide (`f32`) AVX-512F ZMM batched radix-`{3, 5, 7}` transforms,
/// returning the number of leading batch transforms completed.
#[inline]
pub(crate) fn try_fft_odd_batch<F: Float>(
    buf: &mut [Complex<F>],
    len: usize,
    batch: usize,
    inverse: bool,
    scale: Option<F>,
) -> usize {
    if !matches!(len, 3 | 5 | 7) || !avx512f_available() || buf.len() < batch.saturating_mul(len) {
        return 0;
    }

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        // SAFETY: `TypeId` proves `F == f64`, `avx512f` verified, `buf.len() >= batch * len`.
        return unsafe {
            fft_prime_batch_f64_raw(
                buf.as_mut_ptr().cast::<Complex<f64>>(),
                len,
                batch,
                inverse,
                scale.map(Float::to_f64),
            )
        };
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        // SAFETY: `TypeId` proves `F == f32`, `avx512f` verified, `buf.len() >= batch * len`.
        return unsafe {
            fft_prime_batch_f32_raw(
                buf.as_mut_ptr().cast::<Complex<f32>>(),
                len,
                batch,
                inverse,
                scale.map(|s| s.to_f64() as f32),
            )
        };
    }

    0
}
