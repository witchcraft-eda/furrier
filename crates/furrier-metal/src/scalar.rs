//! Sealed scalar abstraction unifying FP32 (`f32`) and ~48-bit double-single (`f64`) GPU plans.

#![deny(unsafe_op_in_unsafe_fn)]

use broomstick_complex::{Complex, Complex32, Complex64};
use broomstick_core::Float;
use cauldrun_metal::{
    MetalContext, MetalError, MetalPipeline, SharedMetalBuffer, ds_to_f64, f64_to_ds,
};

use crate::msl::{CoreKernels, ExtraKernels, MetalFftKernels, TgRadix2DsParams, TgRadix2Params};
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

        #[inline]
        fn tg_radix2_sram_bytes(n: usize) -> usize {
            align_up_16(n * Self::COMPLEX_BYTES)
        }

        #[inline]
        fn tg_radix2_batched_sram_bytes(n: usize, ffts_per_tg: usize) -> usize {
            align_up_16(n * ffts_per_tg * Self::COMPLEX_BYTES)
        }

        #[inline]
        fn tg_high_radix_sram_bytes(n: usize) -> usize {
            align_up_16(n * Self::COMPLEX_BYTES)
        }

        #[inline]
        fn tg_mixed_sram_stride(n: usize) -> usize {
            let total = 2 * n;
            if Self::IS_DS {
                total + (total >> 3)
            } else {
                total + (total >> 4)
            }
        }

        #[inline]
        fn tg_mixed_sram_bytes(n: usize) -> usize {
            align_up_16(Self::tg_mixed_sram_stride(n) * Self::COMPLEX_BYTES)
        }

        #[inline]
        fn tg_mixed_batched_sram_bytes(n: usize, ffts_per_tg: usize) -> usize {
            align_up_16(Self::tg_mixed_sram_stride(n) * ffts_per_tg * Self::COMPLEX_BYTES)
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

        /// Stage `batch` contiguous real signals of length `src_len` directly into a UMA buffer
        /// with stride `dst_stride` and zero padding in `[src_len..dst_stride]` (zero staging Vec).
        fn upload_real_strided_zero_padded(
            src: &[Self],
            src_len: usize,
            dst_stride: usize,
            batch: usize,
            dst: &mut SharedMetalBuffer,
        );

        /// Read `batch` real outputs of length `dst_len` directly out of a UMA buffer with stride
        /// `src_stride` (zero staging Vec).
        fn download_real_strided(
            src: &SharedMetalBuffer,
            src_stride: usize,
            dst_len: usize,
            batch: usize,
            dst: &mut [Self],
        );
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

        fn upload_real_strided_zero_padded(
            src: &[f32],
            src_len: usize,
            dst_stride: usize,
            batch: usize,
            dst: &mut SharedMetalBuffer,
        ) {
            let gpu = dst.as_mut_slice::<f32>(batch * dst_stride);
            for (b, row_src) in src.chunks_exact(src_len).take(batch).enumerate() {
                let row_dst = &mut gpu[b * dst_stride..(b + 1) * dst_stride];
                row_dst[..src_len].copy_from_slice(row_src);
                row_dst[src_len..].fill(0.0_f32);
            }
        }

        fn download_real_strided(
            src: &SharedMetalBuffer,
            src_stride: usize,
            dst_len: usize,
            batch: usize,
            dst: &mut [f32],
        ) {
            let gpu = src.as_slice::<f32>(batch * src_stride);
            for (b, row_dst) in dst.chunks_exact_mut(dst_len).take(batch).enumerate() {
                let row_src = &gpu[b * src_stride..b * src_stride + dst_len];
                row_dst.copy_from_slice(row_src);
            }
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

        fn upload_real_strided_zero_padded(
            src: &[f64],
            src_len: usize,
            dst_stride: usize,
            batch: usize,
            dst: &mut SharedMetalBuffer,
        ) {
            let gpu = dst.as_mut_slice::<[f32; 2]>(batch * dst_stride);
            for (b, row_src) in src.chunks_exact(src_len).take(batch).enumerate() {
                let row_dst = &mut gpu[b * dst_stride..(b + 1) * dst_stride];
                for (slot, &x) in row_dst[..src_len].iter_mut().zip(row_src.iter()) {
                    *slot = f64_to_ds(x);
                }
                row_dst[src_len..].fill([0.0_f32, 0.0_f32]);
            }
        }

        fn download_real_strided(
            src: &SharedMetalBuffer,
            src_stride: usize,
            dst_len: usize,
            batch: usize,
            dst: &mut [f64],
        ) {
            let gpu = src.as_slice::<[f32; 2]>(batch * src_stride);
            for (b, row_dst) in dst.chunks_exact_mut(dst_len).take(batch).enumerate() {
                let row_src = &gpu[b * src_stride..b * src_stride + dst_len];
                for (slot, &raw) in row_dst.iter_mut().zip(row_src.iter()) {
                    *slot = ds_to_f64(raw);
                }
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
    fn ensure_core(k: &'static MetalFftKernels) -> Result<&'static CoreKernels, MetalError> {
        k.core(Self::IS_DS)
    }

    #[inline]
    fn ensure_extra(k: &'static MetalFftKernels) -> Result<&'static ExtraKernels, MetalError> {
        k.extra(Self::IS_DS)
    }

    #[inline]
    fn core(k: &'static MetalFftKernels) -> &'static CoreKernels {
        k.core_cached(Self::IS_DS)
    }

    #[inline]
    fn extra(k: &'static MetalFftKernels) -> &'static ExtraKernels {
        k.extra_cached(Self::IS_DS)
    }

    #[inline]
    fn pipe_tg_radix2(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).fft_tg_radix2
    }

    #[inline]
    fn pipe_tg_radix2_batched(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).fft_tg_radix2_batched
    }

    #[inline]
    fn pipe_tg_high_radix(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).fft_tg_high_radix
    }

    #[inline]
    fn pipe_rfft_tg_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).rfft_tg_even
    }

    #[inline]
    fn pipe_irfft_tg_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).irfft_tg_even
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
        &Self::core(k).fft_tg_mixed
    }

    #[inline]
    fn pipe_tg_mixed_batched(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).fft_tg_mixed_batched
    }

    #[inline]
    fn pipe_stockham(k: &'static MetalFftKernels, radix: GpuRadix) -> &'static MetalPipeline {
        let c = Self::core(k);
        match radix {
            GpuRadix::R2 => &c.stockham_r2,
            GpuRadix::R3 => &c.stockham_r3,
            GpuRadix::R4 => &c.stockham_r4,
            GpuRadix::R5 => &c.stockham_r5,
            GpuRadix::R7 => &c.stockham_r7,
            GpuRadix::R8 => &c.stockham_r8,
        }
    }

    #[inline]
    fn pipe_scale_copy(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).scale_copy
    }

    #[inline]
    fn pipe_four_step_twiddle(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).four_step_twiddle
    }

    #[inline]
    fn pipe_bluestein_prep(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).bluestein_prep
    }

    #[inline]
    fn pipe_bluestein_mul(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).bluestein_mul
    }

    #[inline]
    fn pipe_bluestein_finish(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).bluestein_finish
    }

    #[inline]
    fn pipe_rfft_unpack_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).rfft_unpack_even
    }

    #[inline]
    fn pipe_irfft_pack_even(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).irfft_pack_even
    }

    #[inline]
    fn pipe_real_to_complex(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).real_to_complex
    }

    #[inline]
    fn pipe_slice_spectrum(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).slice_spectrum
    }

    #[inline]
    fn pipe_expand_hermitian(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).expand_hermitian
    }

    #[inline]
    fn pipe_complex_to_real(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).complex_to_real
    }

    #[inline]
    fn pipe_transpose_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).transpose_2d
    }

    #[inline]
    fn pipe_transpose_real_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).transpose_real_2d
    }

    #[inline]
    fn pipe_conv1d_tg_fused(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).conv1d_tg_fused
    }

    #[inline]
    fn pipe_conv1d_tg_ola(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).conv1d_tg_ola
    }

    #[inline]
    fn pipe_zero_real(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).zero_real
    }

    #[inline]
    fn pipe_conv2d_ols_gather(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).conv2d_ols_gather
    }

    #[inline]
    fn pipe_conv2d_ols_scatter(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).conv2d_ols_scatter
    }

    #[inline]
    fn pipe_conv3d_ols_gather(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).conv3d_ols_gather
    }

    #[inline]
    fn pipe_conv3d_ols_scatter(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::core(k).conv3d_ols_scatter
    }

    #[inline]
    fn pipe_dct1_reflect(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct1_reflect
    }

    #[inline]
    fn pipe_dct1_extract(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct1_extract
    }

    #[inline]
    fn pipe_dst1_reflect(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dst1_reflect
    }

    #[inline]
    fn pipe_dst1_extract(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dst1_extract
    }

    #[inline]
    fn pipe_dct2_reorder(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct2_reorder
    }

    #[inline]
    fn pipe_dct2_post(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct2_post
    }

    #[inline]
    fn pipe_dct3_pre(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct3_pre
    }

    #[inline]
    fn pipe_dct3_unreorder(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct3_unreorder
    }

    #[inline]
    fn pipe_dct4_even_pre(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct4_even_pre
    }

    #[inline]
    fn pipe_dct4_even_post(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct4_even_post
    }

    #[inline]
    fn pipe_dct4_odd_pre(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct4_odd_pre
    }

    #[inline]
    fn pipe_dct4_odd_post(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).dct4_odd_post
    }

    #[inline]
    fn pipe_cmul_broadcast(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).cmul_broadcast
    }

    #[inline]
    fn pipe_stft_frame_window(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).stft_frame_window
    }

    #[inline]
    fn pipe_welch_frame_window(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).welch_frame_window
    }

    #[inline]
    fn pipe_welch_power_accum(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).welch_power_accum
    }

    #[inline]
    fn pipe_torus_scatter_dense(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).torus_scatter_dense
    }

    #[inline]
    fn pipe_torus_gather(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).torus_gather
    }

    #[inline]
    fn pipe_nufft_spread_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_spread_1d
    }

    #[inline]
    fn pipe_nufft_spread_1d_indexed(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_spread_1d_indexed
    }

    #[inline]
    fn pipe_nufft_deconv_extract_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_extract_1d
    }

    #[inline]
    fn pipe_nufft_deconv_pad_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_pad_1d
    }

    #[inline]
    fn pipe_nufft_interp_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_interp_1d
    }

    #[inline]
    fn pipe_nufft_spread_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_spread_2d
    }

    #[inline]
    fn pipe_nufft_deconv_extract_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_extract_2d
    }

    #[inline]
    fn pipe_nufft_deconv_pad_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_pad_2d
    }

    #[inline]
    fn pipe_nufft_interp_2d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_interp_2d
    }

    #[inline]
    fn pipe_nufft_spread_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_spread_3d
    }

    #[inline]
    fn pipe_nufft_deconv_extract_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_extract_3d
    }

    #[inline]
    fn pipe_nufft_deconv_pad_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_pad_3d
    }

    #[inline]
    fn pipe_nufft_interp_3d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_interp_3d
    }

    #[inline]
    fn pipe_apft_freq_to_time(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).apft_freq_to_time
    }

    #[inline]
    fn pipe_apft_time_to_freq(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).apft_time_to_freq
    }

    #[inline]
    fn pipe_nufft_zero_u32(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_zero_u32
    }

    #[inline]
    fn pipe_nufft_scan_blocks(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_scan_blocks
    }

    #[inline]
    fn pipe_nufft_scan_add_offsets(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_scan_add_offsets
    }

    #[inline]
    fn pipe_nufft_fold_only_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_fold_only_1d
    }

    #[inline]
    fn pipe_nufft_fold_histogram_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_fold_histogram_1d
    }

    #[inline]
    fn pipe_nufft_scatter_1d(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_scatter_1d
    }

    #[inline]
    fn pipe_nufft_spread_1d_batched(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_spread_1d_batched
    }

    #[inline]
    fn pipe_nufft_deconv_extract_1d_batched(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_extract_1d_batched
    }

    #[inline]
    fn pipe_nufft_deconv_pad_1d_batched(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_deconv_pad_1d_batched
    }

    #[inline]
    fn pipe_nufft_interp_1d_batched(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).nufft_interp_1d_batched
    }

    #[inline]
    fn pipe_czt_prep_real(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).czt_prep_real
    }

    #[inline]
    fn pipe_channelizer_analyze_fir_complex(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).channelizer_analyze_fir_complex
    }

    #[inline]
    fn pipe_channelizer_analyze_fir_real(k: &'static MetalFftKernels) -> &'static MetalPipeline {
        &Self::extra(k).channelizer_analyze_fir_real
    }

    #[inline]
    fn pipe_channelizer_synthesize_fir_complex(
        k: &'static MetalFftKernels,
    ) -> &'static MetalPipeline {
        &Self::extra(k).channelizer_synthesize_fir_complex
    }
}

impl<S: MetalScalar> MetalKernelsExt for S {}

/// Upload a slice of complex values `src` into a Unified-Memory [`SharedMetalBuffer`] (`dst`),
/// converting `f64` automatically to Metal double-single (`[f32; 4]`) or `f32` to `[f32; 2]`.
///
/// # Errors
///
/// Returns [`crate::MetalFftError::Metal`] if `dst` is too small for `src`.
pub fn upload_complex_shared<S: MetalScalar>(
    src: &[Complex<S>],
    dst: &mut SharedMetalBuffer,
) -> Result<(), crate::MetalFftError> {
    let need = src
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if dst.logical_bytes() < need {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "SharedMetalBuffer too small for complex upload ({} < {need} bytes)",
                dst.logical_bytes()
            ),
        }
        .into());
    }

    if !src.is_empty() {
        S::upload_complex(src, dst);
    }

    Ok(())
}

/// Download complex values from a Unified-Memory [`SharedMetalBuffer`] (`src`) into `dst`,
/// decoding Metal double-single (`[f32; 4]`) back to `f64` or `[f32; 2]` to `f32`.
///
/// # Errors
///
/// Returns [`crate::MetalFftError::Metal`] if `src` is too small for `dst`.
pub fn download_complex_shared<S: MetalScalar>(
    src: &SharedMetalBuffer,
    dst: &mut [Complex<S>],
) -> Result<(), crate::MetalFftError> {
    let need = dst
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if src.logical_bytes() < need {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "SharedMetalBuffer too small for complex download ({} < {need} bytes)",
                src.logical_bytes()
            ),
        }
        .into());
    }

    if !dst.is_empty() {
        S::download_complex(src, dst);
    }

    Ok(())
}

/// Upload a slice of real values `src` into a Unified-Memory [`SharedMetalBuffer`] (`dst`),
/// converting `f64` automatically to Metal double-single (`[f32; 2]`) or `f32` to `f32`.
///
/// # Errors
///
/// Returns [`crate::MetalFftError::Metal`] if `dst` is too small for `src`.
pub fn upload_real_shared<S: MetalScalar>(
    src: &[S],
    dst: &mut SharedMetalBuffer,
) -> Result<(), crate::MetalFftError> {
    let need = src
        .len()
        .checked_mul(S::REAL_BYTES)
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if dst.logical_bytes() < need {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "SharedMetalBuffer too small for real upload ({} < {need} bytes)",
                dst.logical_bytes()
            ),
        }
        .into());
    }

    if !src.is_empty() {
        S::upload_real(src, dst);
    }

    Ok(())
}

/// Download real values from a Unified-Memory [`SharedMetalBuffer`] (`src`) into `dst`,
/// decoding Metal double-single (`[f32; 2]`) back to `f64` or `f32` to `f32`.
///
/// # Errors
///
/// Returns [`crate::MetalFftError::Metal`] if `src` is too small for `dst`.
pub fn download_real_shared<S: MetalScalar>(
    src: &SharedMetalBuffer,
    dst: &mut [S],
) -> Result<(), crate::MetalFftError> {
    let need = dst
        .len()
        .checked_mul(S::REAL_BYTES)
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if src.logical_bytes() < need {
        return Err(MetalError::InvalidArgument {
            message: format!(
                "SharedMetalBuffer too small for real download ({} < {need} bytes)",
                src.logical_bytes()
            ),
        }
        .into());
    }

    if !dst.is_empty() {
        S::download_real(src, dst);
    }

    Ok(())
}
