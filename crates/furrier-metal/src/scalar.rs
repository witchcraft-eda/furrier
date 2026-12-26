//! Sealed scalar abstraction unifying FP32 (`f32`) and ~48-bit double-single (`f64`) GPU plans.

#![deny(unsafe_op_in_unsafe_fn)]

use broomstick_complex::{Complex, Complex32, Complex64};
use broomstick_core::Float;
use cauldrun_metal::{
    MetalContext, MetalError, MetalPipeline, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};

use crate::msl::{MetalFftKernels, TgRadix2DsParams, TgRadix2Params};
use crate::plan1d::{GpuRadix, ParamBox};

#[inline]
const fn align_up_16(bytes: usize) -> usize {
    (bytes + 15) & !15
}

#[inline]
pub(crate) fn c64_to_ds(re: f64, im: f64) -> [f32; 4] {
    let r = f64_to_ds(re);
    let i = f64_to_ds(im);
    [r[0], r[1], i[0], i[1]]
}

#[inline]
pub(crate) fn ds_to_c64(v: [f32; 4]) -> Complex64 {
    Complex64::new(ds_to_f64([v[0], v[1]]), ds_to_f64([v[2], v[3]]))
}

/// Bulk-copy `Complex32` (`#[repr(C)] { re: f32, im: f32 }`) into GPU `[f32; 2]` staging slice.
#[inline]
fn copy_c32_to_gpu(src: &[Complex32], dst: &mut [[f32; 2]]) {
    const {
        assert!(size_of::<Complex32>() == size_of::<[f32; 2]>());
        assert!(align_of::<Complex32>() == align_of::<[f32; 2]>());
    }

    assert_eq!(src.len(), dst.len());

    // SAFETY: `Complex32` is `#[repr(C)] { re: f32, im: f32 }`, identical in layout to `[f32; 2]`,
    // and slices are non-overlapping and equal in length.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr().cast::<[f32; 2]>(), dst.as_mut_ptr(), src.len());
    }
}

/// Bulk-copy GPU `[f32; 2]` staging slice back into `Complex32` host slice.
#[inline]
fn copy_gpu_to_c32(src: &[[f32; 2]], dst: &mut [Complex32]) {
    const {
        assert!(size_of::<Complex32>() == size_of::<[f32; 2]>());
        assert!(align_of::<Complex32>() == align_of::<[f32; 2]>());
    }

    assert_eq!(src.len(), dst.len());

    // SAFETY: `Complex32` is `#[repr(C)] { re: f32, im: f32 }`, identical in layout to `[f32; 2]`,
    // and slices are non-overlapping and equal in length.
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.as_ptr().cast::<Complex32>(),
            dst.as_mut_ptr(),
            src.len(),
        );
    }
}

mod sealed {
    use super::*;

    pub trait Sealed: Float + Sized + 'static {
        const IS_DS: bool;
        const COMPLEX_BYTES: usize;
        const REAL_BYTES: usize;
        const TG_HIGH_RADIX_MAX_LEN: usize;
        const TG_MIXED_MAX_LEN: usize;
        const ONE_SCALE: [f32; 2] = [1.0, 0.0];
        const LABEL: &'static str;

        fn scale_from_f64(s: f64) -> [f32; 2];

        #[inline]
        fn is_unit_scale(s: [f32; 2]) -> bool {
            s[0] == 1.0 && s[1] == 0.0
        }

        fn tg_radix2_sram_bytes(n: usize) -> usize;

        #[inline]
        fn tg_high_radix_sram_bytes(n: usize) -> usize {
            align_up_16(n * Self::COMPLEX_BYTES)
        }

        #[inline]
        fn tg_mixed_sram_bytes(n: usize) -> usize {
            align_up_16(2 * n * Self::COMPLEX_BYTES)
        }

        fn alloc_complex_table(
            ctx: &MetalContext,
            vals: &[(f64, f64)],
        ) -> Result<SharedMetalBuffer, MetalError>;

        fn alloc_real_table(
            ctx: &MetalContext,
            vals: &[Self],
        ) -> Result<SharedMetalBuffer, MetalError>;

        fn upload_complex(src: &[Complex<Self>], dst: &mut SharedMetalBuffer);
        fn download_complex(src: &SharedMetalBuffer, dst: &mut [Complex<Self>]);
        fn upload_real(src: &[Self], dst: &mut SharedMetalBuffer);
        fn download_real(src: &SharedMetalBuffer, dst: &mut [Self]);
    }

    impl Sealed for f32 {
        const IS_DS: bool = false;
        const COMPLEX_BYTES: usize = size_of::<[f32; 2]>();
        const REAL_BYTES: usize = size_of::<f32>();
        const TG_HIGH_RADIX_MAX_LEN: usize = 4096;
        const TG_MIXED_MAX_LEN: usize = 1024;
        const LABEL: &'static str = "f32";

        #[inline]
        fn scale_from_f64(s: f64) -> [f32; 2] {
            [s as f32, 0.0]
        }

        #[inline]
        fn tg_radix2_sram_bytes(n: usize) -> usize {
            align_up_16((n + (n >> 4)) * Self::COMPLEX_BYTES)
        }

        fn alloc_complex_table(
            ctx: &MetalContext,
            vals: &[(f64, f64)],
        ) -> Result<SharedMetalBuffer, MetalError> {
            let len = vals.len().max(1);
            let mut buf = ctx.alloc_shared::<[f32; 2]>(len)?;

            if !vals.is_empty() {
                for (dst, &(re, im)) in buf
                    .as_mut_slice::<[f32; 2]>(vals.len())
                    .iter_mut()
                    .zip(vals.iter())
                {
                    *dst = [re as f32, im as f32];
                }
            }

            Ok(buf)
        }

        fn alloc_real_table(
            ctx: &MetalContext,
            vals: &[f32],
        ) -> Result<SharedMetalBuffer, MetalError> {
            let len = vals.len().max(1);
            let mut buf = ctx.alloc_shared::<f32>(len)?;
            if !vals.is_empty() {
                buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
            }
            Ok(buf)
        }

        #[inline]
        fn upload_complex(src: &[Complex<f32>], dst: &mut SharedMetalBuffer) {
            copy_c32_to_gpu(src, dst.as_mut_slice::<[f32; 2]>(src.len()));
        }

        #[inline]
        fn download_complex(src: &SharedMetalBuffer, dst: &mut [Complex<f32>]) {
            copy_gpu_to_c32(src.as_slice::<[f32; 2]>(dst.len()), dst);
        }

        #[inline]
        fn upload_real(src: &[f32], dst: &mut SharedMetalBuffer) {
            dst.as_mut_slice::<f32>(src.len()).copy_from_slice(src);
        }

        #[inline]
        fn download_real(src: &SharedMetalBuffer, dst: &mut [f32]) {
            dst.copy_from_slice(src.as_slice::<f32>(dst.len()));
        }
    }

    impl Sealed for f64 {
        const IS_DS: bool = true;
        const COMPLEX_BYTES: usize = size_of::<[f32; 4]>();
        const REAL_BYTES: usize = size_of::<[f32; 2]>();
        const TG_HIGH_RADIX_MAX_LEN: usize = 2048;
        const TG_MIXED_MAX_LEN: usize = 512;
        const LABEL: &'static str = "f64(ds)";

        #[inline]
        fn scale_from_f64(s: f64) -> [f32; 2] {
            f64_to_ds(s)
        }

        #[inline]
        fn tg_radix2_sram_bytes(n: usize) -> usize {
            align_up_16((n + (n >> 3)) * Self::COMPLEX_BYTES)
        }

        fn alloc_complex_table(
            ctx: &MetalContext,
            vals: &[(f64, f64)],
        ) -> Result<SharedMetalBuffer, MetalError> {
            let len = vals.len().max(1);
            let mut buf = ctx.alloc_shared::<[f32; 4]>(len)?;

            if !vals.is_empty() {
                for (dst, &(re, im)) in buf
                    .as_mut_slice::<[f32; 4]>(vals.len())
                    .iter_mut()
                    .zip(vals.iter())
                {
                    *dst = c64_to_ds(re, im);
                }
            }

            Ok(buf)
        }

        fn alloc_real_table(
            ctx: &MetalContext,
            vals: &[f64],
        ) -> Result<SharedMetalBuffer, MetalError> {
            let len = vals.len().max(1);
            let mut buf = ctx.alloc_shared::<[f32; 2]>(len)?;
            if !vals.is_empty() {
                for (dst, &x) in buf
                    .as_mut_slice::<[f32; 2]>(vals.len())
                    .iter_mut()
                    .zip(vals.iter())
                {
                    *dst = f64_to_ds(x);
                }
            }
            Ok(buf)
        }

        #[inline]
        fn upload_complex(src: &[Complex<f64>], dst: &mut SharedMetalBuffer) {
            for (slot, z) in dst
                .as_mut_slice::<[f32; 4]>(src.len())
                .iter_mut()
                .zip(src.iter())
            {
                *slot = c64_to_ds(z.re, z.im);
            }
        }

        #[inline]
        fn download_complex(src: &SharedMetalBuffer, dst: &mut [Complex<f64>]) {
            let len = dst.len();
            for (slot, &raw) in dst.iter_mut().zip(src.as_slice::<[f32; 4]>(len).iter()) {
                *slot = ds_to_c64(raw);
            }
        }

        #[inline]
        fn upload_real(src: &[f64], dst: &mut SharedMetalBuffer) {
            for (slot, &x) in dst
                .as_mut_slice::<[f32; 2]>(src.len())
                .iter_mut()
                .zip(src.iter())
            {
                *slot = f64_to_ds(x);
            }
        }

        #[inline]
        fn download_real(src: &SharedMetalBuffer, dst: &mut [f64]) {
            let len = dst.len();
            for (slot, &raw) in dst.iter_mut().zip(src.as_slice::<[f32; 2]>(len).iter()) {
                *slot = ds_to_f64(raw);
            }
        }
    }
}

/// Scalar precision supported by Apple Silicon Metal GPU FFT plans:
/// - `f32`: native single-precision FP32 (`[f32; 2]` complex on GPU).
/// - `f64`: Knuth/Dekker ~48-bit double-single (`[f32; 4]` complex on GPU, `< 1e-11` vs CPU `f64`).
///
/// This trait is sealed and implemented only for `f32` and `f64`.
pub trait MetalScalar: Float + sealed::Sealed + 'static {}

impl MetalScalar for f32 {}
impl MetalScalar for f64 {}

/// Crate-internal pipeline selectors parameterized by `S: MetalScalar` (compile-time constant dispatch).
pub(crate) trait MetalKernelsExt: MetalScalar {
    #[inline]
    fn pipe_tg_radix2(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.fft_tg_radix2_ds
        } else {
            &k.fft_tg_radix2_f32
        }
    }

    #[inline]
    fn pipe_tg_high_radix(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.fft_tg_high_radix_ds
        } else {
            &k.fft_tg_high_radix_f32
        }
    }

    #[inline]
    fn pipe_rfft_tg_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.rfft_tg_even_ds
        } else {
            &k.rfft_tg_even_f32
        }
    }

    #[inline]
    fn pipe_irfft_tg_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.irfft_tg_even_ds
        } else {
            &k.irfft_tg_even_f32
        }
    }

    #[inline]
    fn tg_radix2_param(n: u32, log2_n: u32, inverse: u32, scale: [f32; 2]) -> ParamBox {
        if Self::IS_DS {
            ParamBox::TgRadix2Ds(TgRadix2DsParams {
                n,
                log2_n,
                inverse,
                _pad0: 0,
                scale_hi: scale[0],
                scale_lo: scale[1],
                _pad1: 0,
                _pad2: 0,
            })
        } else {
            ParamBox::TgRadix2(TgRadix2Params {
                n,
                log2_n,
                inverse,
                scale: scale[0],
            })
        }
    }

    #[inline]
    fn pipe_tg_mixed(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.fft_tg_mixed_ds
        } else {
            &k.fft_tg_mixed_f32
        }
    }

    #[inline]
    fn pipe_stockham(k: &'static MetalFftKernels, radix: GpuRadix) -> &'static MetalPipeline {
        if Self::IS_DS {
            match radix {
                GpuRadix::R2 => &k.stockham_r2_ds,
                GpuRadix::R3 => &k.stockham_r3_ds,
                GpuRadix::R4 => &k.stockham_r4_ds,
                GpuRadix::R5 => &k.stockham_r5_ds,
                GpuRadix::R7 => &k.stockham_r7_ds,
                GpuRadix::R8 => &k.stockham_r8_ds,
            }
        } else {
            match radix {
                GpuRadix::R2 => &k.stockham_r2_f32,
                GpuRadix::R3 => &k.stockham_r3_f32,
                GpuRadix::R4 => &k.stockham_r4_f32,
                GpuRadix::R5 => &k.stockham_r5_f32,
                GpuRadix::R7 => &k.stockham_r7_f32,
                GpuRadix::R8 => &k.stockham_r8_f32,
            }
        }
    }

    #[inline]
    fn pipe_scale_copy(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.scale_copy_ds
        } else {
            &k.scale_copy_f32
        }
    }

    #[inline]
    fn pipe_four_step_twiddle(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.four_step_twiddle_ds
        } else {
            &k.four_step_twiddle_f32
        }
    }

    #[inline]
    fn pipe_bluestein_prep(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.bluestein_prep_ds
        } else {
            &k.bluestein_prep_f32
        }
    }

    #[inline]
    fn pipe_bluestein_mul(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.bluestein_mul_ds
        } else {
            &k.bluestein_mul_f32
        }
    }

    #[inline]
    fn pipe_bluestein_finish(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.bluestein_finish_ds
        } else {
            &k.bluestein_finish_f32
        }
    }

    #[inline]
    fn pipe_rfft_unpack_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.rfft_unpack_even_ds
        } else {
            &k.rfft_unpack_even_f32
        }
    }

    #[inline]
    fn pipe_irfft_pack_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.irfft_pack_even_ds
        } else {
            &k.irfft_pack_even_f32
        }
    }

    #[inline]
    fn pipe_real_to_complex(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.real_to_complex_ds
        } else {
            &k.real_to_complex_f32
        }
    }

    #[inline]
    fn pipe_slice_spectrum(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.slice_spectrum_ds
        } else {
            &k.slice_spectrum_f32
        }
    }

    #[inline]
    fn pipe_expand_hermitian(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.expand_hermitian_ds
        } else {
            &k.expand_hermitian_f32
        }
    }

    #[inline]
    fn pipe_complex_to_real(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.complex_to_real_ds
        } else {
            &k.complex_to_real_f32
        }
    }

    #[inline]
    fn pipe_transpose_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.transpose_2d_ds
        } else {
            &k.transpose_2d_f32
        }
    }

    #[inline]
    fn pipe_transpose_real_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.transpose_real_2d_ds
        } else {
            &k.transpose_real_2d_f32
        }
    }

    #[inline]
    fn pipe_dct1_reflect(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct1_reflect_ds
        } else {
            &k.dct1_reflect_f32
        }
    }

    #[inline]
    fn pipe_dct1_extract(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct1_extract_ds
        } else {
            &k.dct1_extract_f32
        }
    }

    #[inline]
    fn pipe_dst1_reflect(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dst1_reflect_ds
        } else {
            &k.dst1_reflect_f32
        }
    }

    #[inline]
    fn pipe_dst1_extract(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dst1_extract_ds
        } else {
            &k.dst1_extract_f32
        }
    }

    #[inline]
    fn pipe_dct2_reorder(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct2_reorder_ds
        } else {
            &k.dct2_reorder_f32
        }
    }

    #[inline]
    fn pipe_dct2_post(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct2_post_ds
        } else {
            &k.dct2_post_f32
        }
    }

    #[inline]
    fn pipe_dct3_pre(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct3_pre_ds
        } else {
            &k.dct3_pre_f32
        }
    }

    #[inline]
    fn pipe_dct3_unreorder(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct3_unreorder_ds
        } else {
            &k.dct3_unreorder_f32
        }
    }

    #[inline]
    fn pipe_dct4_even_pre(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct4_even_pre_ds
        } else {
            &k.dct4_even_pre_f32
        }
    }

    #[inline]
    fn pipe_dct4_even_post(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct4_even_post_ds
        } else {
            &k.dct4_even_post_f32
        }
    }

    #[inline]
    fn pipe_dct4_odd_pre(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct4_odd_pre_ds
        } else {
            &k.dct4_odd_pre_f32
        }
    }

    #[inline]
    fn pipe_dct4_odd_post(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.dct4_odd_post_ds
        } else {
            &k.dct4_odd_post_f32
        }
    }

    #[inline]
    fn pipe_cmul_broadcast(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.cmul_broadcast_ds
        } else {
            &k.cmul_broadcast_f32
        }
    }

    #[inline]
    fn pipe_stft_frame_window(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.stft_frame_window_ds
        } else {
            &k.stft_frame_window_f32
        }
    }

    #[inline]
    fn pipe_welch_frame_window(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.welch_frame_window_ds
        } else {
            &k.welch_frame_window_f32
        }
    }

    #[inline]
    fn pipe_welch_power_accum(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.welch_power_accum_ds
        } else {
            &k.welch_power_accum_f32
        }
    }

    #[inline]
    fn pipe_zero_complex(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.zero_complex_ds
        } else {
            &k.zero_complex_f32
        }
    }

    #[inline]
    fn pipe_torus_scatter(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.torus_scatter_ds
        } else {
            &k.torus_scatter_f32
        }
    }

    #[inline]
    fn pipe_torus_gather(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.torus_gather_ds
        } else {
            &k.torus_gather_f32
        }
    }

    #[inline]
    fn pipe_nufft_spread_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_spread_1d_ds
        } else {
            &k.nufft_spread_1d_f32
        }
    }

    #[inline]
    fn pipe_nufft_deconv_extract_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_deconv_extract_1d_ds
        } else {
            &k.nufft_deconv_extract_1d_f32
        }
    }

    #[inline]
    fn pipe_nufft_deconv_pad_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_deconv_pad_1d_ds
        } else {
            &k.nufft_deconv_pad_1d_f32
        }
    }

    #[inline]
    fn pipe_nufft_interp_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_interp_1d_ds
        } else {
            &k.nufft_interp_1d_f32
        }
    }

    #[inline]
    fn pipe_nufft_spread_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_spread_2d_ds
        } else {
            &k.nufft_spread_2d_f32
        }
    }

    #[inline]
    fn pipe_nufft_deconv_extract_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_deconv_extract_2d_ds
        } else {
            &k.nufft_deconv_extract_2d_f32
        }
    }

    #[inline]
    fn pipe_nufft_deconv_pad_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_deconv_pad_2d_ds
        } else {
            &k.nufft_deconv_pad_2d_f32
        }
    }

    #[inline]
    fn pipe_nufft_interp_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_interp_2d_ds
        } else {
            &k.nufft_interp_2d_f32
        }
    }

    #[inline]
    fn pipe_nufft_spread_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_spread_3d_ds
        } else {
            &k.nufft_spread_3d_f32
        }
    }

    #[inline]
    fn pipe_nufft_deconv_extract_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_deconv_extract_3d_ds
        } else {
            &k.nufft_deconv_extract_3d_f32
        }
    }

    #[inline]
    fn pipe_nufft_deconv_pad_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_deconv_pad_3d_ds
        } else {
            &k.nufft_deconv_pad_3d_f32
        }
    }

    #[inline]
    fn pipe_nufft_interp_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.nufft_interp_3d_ds
        } else {
            &k.nufft_interp_3d_f32
        }
    }

    #[inline]
    fn pipe_apft_freq_to_time(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.apft_freq_to_time_ds
        } else {
            &k.apft_freq_to_time_f32
        }
    }

    #[inline]
    fn pipe_apft_time_to_freq(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        if Self::IS_DS {
            &k.apft_time_to_freq_ds
        } else {
            &k.apft_time_to_freq_f32
        }
    }
}

impl<S: MetalScalar> MetalKernelsExt for S {}
