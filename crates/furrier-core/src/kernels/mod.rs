//! Butterfly stage dispatch (portable baseline + unified NEON / AVX2 / WASM SIMD kernels).

pub(crate) mod codelets;
pub(crate) mod portable;
pub(crate) mod split;

#[cfg(all(
    feature = "simd",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
pub(crate) mod simd;

use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;

/// View an initialized `Copy` slice as `&mut [MaybeUninit<T>]`.
///
/// # Safety
/// The caller must never write uninitialized bytes into the returned slice.
#[inline]
pub(crate) unsafe fn as_uninit_slice_mut<T: Copy>(slice: &mut [T]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` has identical size and alignment to `T`.
    unsafe {
        core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<MaybeUninit<T>>(), slice.len())
    }
}

/// Convert a fully-initialized `&mut [MaybeUninit<T>]` into `&mut [T]`.
///
/// # Safety
/// Every element of `slice` must have been initialized before calling this function.
#[inline]
pub(crate) unsafe fn assume_init_slice_mut<T>(slice: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: caller guarantees every element is initialized and layout matches `T`.
    unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), slice.len()) }
}

macro_rules! forward_stage_dispatch {
    ($fn_name:ident, $try_simd:ident) => {
        #[inline]
        pub(crate) fn $fn_name<F: Float>(
            src: &[Complex<F>],
            dst: &mut [MaybeUninit<Complex<F>>],
            m: usize,
            q: usize,
            twiddles: &[Complex<F>],
            inverse: bool,
        ) {
            #[cfg(all(
                feature = "simd",
                any(
                    target_arch = "aarch64",
                    target_arch = "x86_64",
                    all(target_arch = "wasm32", target_feature = "simd128"),
                )
            ))]
            {
                if simd::$try_simd(src, dst, m, q, twiddles, inverse) {
                    return;
                }
            }

            portable::$fn_name(src, dst, m, q, twiddles, inverse);
        }
    };
}

forward_stage_dispatch!(stage_radix2, try_stage_radix2);
forward_stage_dispatch!(stage_radix3, try_stage_radix3);
forward_stage_dispatch!(stage_radix4, try_stage_radix4);
forward_stage_dispatch!(stage_radix5, try_stage_radix5);
forward_stage_dispatch!(stage_radix7, try_stage_radix7);
forward_stage_dispatch!(stage_radix8, try_stage_radix8);
forward_stage_dispatch!(stage_radix16, try_stage_radix16);
forward_stage_dispatch!(dif_split_radix4, try_dif_split_radix4);
forward_stage_dispatch!(dif_split_radix8, try_dif_split_radix8);

#[inline]
pub(crate) fn rfft_unpack_even_in_place<F: Float>(
    data: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_rfft_unpack_even_in_place(data, twiddles_fwd) {
            return;
        }
    }

    portable::rfft_unpack_even_in_place(data, twiddles_fwd);
}

#[inline]
pub(crate) fn rfft_pack_even<'a, F: Float>(
    spectrum: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    buf: &'a mut [MaybeUninit<Complex<F>>],
    scale: Option<F>,
) -> &'a mut [Complex<F>] {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_rfft_pack_even(spectrum, twiddles_fwd, buf, scale) {
            // SAFETY: `rfft_pack_even` initializes every element `0..buf.len()`.
            return unsafe { assume_init_slice_mut(buf) };
        }
    }

    portable::rfft_pack_even(spectrum, twiddles_fwd, buf, scale);

    // SAFETY: `rfft_pack_even` initializes every element `0..buf.len()`.
    unsafe { assume_init_slice_mut(buf) }
}

/// Multiply `data[i]` by `twiddles[i]` (conjugated when `inverse` is `true`) using SIMD when available.
#[inline]
pub fn cmul_slice_dir<F: Float>(data: &mut [Complex<F>], twiddles: &[Complex<F>], inverse: bool) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_cmul_slice_dir(data, twiddles, inverse) {
            return;
        }
    }

    portable::cmul_slice_dir(data, twiddles, inverse);
}

/// Scale every element of `data` by `scale` using SIMD when available.
#[inline]
pub fn scale_slice<F: Float>(data: &mut [Complex<F>], scale: F) {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        if simd::try_scale_slice(data, scale) {
            return;
        }
    }

    portable::scale_slice(data, scale);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_aos_in_place<F: Float>(
    buf: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter: &[Complex<F>],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        simd::try_vertical_four_step_aos_in_place(
            buf, scr_re, scr_im, n1, n2, s_stride, tw1, tw2, tw_inter, inverse, scale,
        )
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    {
        let _ = (
            buf, scr_re, scr_im, n1, n2, s_stride, tw1, tw2, tw_inter, inverse, scale,
        );
        false
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_aos_out_of_place<F: Float>(
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter: &[Complex<F>],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        simd::try_vertical_four_step_aos_out_of_place(
            input, output, scr_re, scr_im, n1, n2, s_stride, tw1, tw2, tw_inter, inverse, scale,
        )
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    {
        let _ = (
            input, output, scr_re, scr_im, n1, n2, s_stride, tw1, tw2, tw_inter, inverse, scale,
        );
        false
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn try_vertical_four_step_split_in_place<F: Float>(
    re: &mut [F],
    im: &mut [F],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    n1: usize,
    n2: usize,
    s_stride: usize,
    tw1: &[Complex<F>],
    tw2: &[Complex<F>],
    tw_inter: &[Complex<F>],
    inverse: bool,
    scale: Option<F>,
) -> bool {
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    ))]
    {
        simd::try_vertical_four_step_split_in_place(
            re, im, scr_re, scr_im, n1, n2, s_stride, tw1, tw2, tw_inter, inverse, scale,
        )
    }

    #[cfg(not(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128"),
        )
    )))]
    {
        let _ = (
            re, im, scr_re, scr_im, n1, n2, s_stride, tw1, tw2, tw_inter, inverse, scale,
        );
        false
    }
}
