//! `OnceLock`-cached MSL compute kernel library for FP32 and double-single (`~48`-bit) GPU FFTs.

#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{DS_FLOAT2_MSL_HEADER, MetalContext, MetalError, MetalPipeline, MetalPod};

const SHADER_COMMON: &str = include_str!("../shaders/common.metal");
const SHADER_STOCKHAM_F32: &str = include_str!("../shaders/stockham_f32.metal");
const SHADER_STOCKHAM_DS: &str = include_str!("../shaders/stockham_ds.metal");
const SHADER_TG_SRAM: &str = include_str!("../shaders/tg_sram.metal");
const SHADER_BLUESTEIN: &str = include_str!("../shaders/bluestein.metal");
const SHADER_RFFT: &str = include_str!("../shaders/rfft.metal");
const SHADER_TRANSPOSE: &str = include_str!("../shaders/transpose.metal");
const SHADER_DCT_CONV: &str = include_str!("../shaders/dct_conv.metal");
const SHADER_SPECTRAL: &str = include_str!("../shaders/spectral.metal");
const SHADER_TORUS: &str = include_str!("../shaders/torus.metal");
const SHADER_NUFFT: &str = include_str!("../shaders/nufft.metal");
const SHADER_FP16_APFT: &str = include_str!("../shaders/fp16_and_apft.metal");

/// Parameters for single-pass threadgroup-SRAM radix-2 FP32 FFT (`N <= 1024`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TgRadix2Params {
    pub n: u32,
    pub log2_n: u32,
    pub inverse: u32,
    pub scale: f32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for TgRadix2Params {}

/// Parameters for single-pass threadgroup-SRAM radix-2 double-single FFT (`N <= 1024`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TgRadix2DsParams {
    pub n: u32,
    pub log2_n: u32,
    pub inverse: u32,
    pub _pad0: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub _pad1: u32,
    pub _pad2: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for TgRadix2DsParams {}

/// Maximum stages in register-blocked radix-4/8 SRAM FFT (`N <= 4096` uses at most 4 stages).
pub(crate) const MAX_TG_HIGH_RADIX_STAGES: usize = 6;

/// Parameters for single-pass register-blocked radix-4/8 threadgroup-SRAM FFT and fused RFFT/IRFFT.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TgHighRadixParams {
    pub n: u32,
    pub log2_n: u32,
    pub num_stages: u32,
    pub inverse: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
    pub _pad2: u32,
    pub _pad3: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for TgHighRadixParams {}

/// Maximum Stockham stages supported by single-pass mixed-radix SRAM kernels.
pub(crate) const MAX_TG_MIXED_STAGES: usize = 8;

/// Parameters for single-pass mixed-radix 7-smooth threadgroup-SRAM FFT (FP32 or DS).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TgMixedParams {
    pub n: u32,
    pub num_stages: u32,
    pub inverse: u32,
    pub _pad0: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub radices: [u32; MAX_TG_MIXED_STAGES],
    pub ms: [u32; MAX_TG_MIXED_STAGES],
    pub qs: [u32; MAX_TG_MIXED_STAGES],
    pub tw_offsets: [u32; MAX_TG_MIXED_STAGES],
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for TgMixedParams {}

/// Parameters for one Stockham mixed-radix stage (FP32 or DS).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct StockhamParams {
    pub n: u32,
    pub m: u32,
    pub q: u32,
    pub batch: u32,
    pub tw_offset: u32,
    pub inverse: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` fields with no padding bytes.
unsafe impl MetalPod for StockhamParams {}

/// Parameters for batched four-step inter-factor twiddle multiply (FP32 or DS).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FourStepTwiddleParams {
    pub total: u32,
    pub mat_len: u32,
    pub inverse: u32,
    pub _pad0: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` fields with no padding bytes.
unsafe impl MetalPod for FourStepTwiddleParams {}

/// Parameters for copy / scaling pass (FP32 or DS).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaleCopyParams {
    pub count: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub _pad: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for ScaleCopyParams {}

/// Parameters for Bluestein prep / pointwise multiply / finish passes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BluesteinParams {
    pub n: u32,
    pub m: u32,
    pub batch: u32,
    pub inverse: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for BluesteinParams {}

/// Parameters for RFFT / IRFFT packing and unpacking passes (FP32 or DS).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RfftParams {
    pub n: u32,
    pub half: u32,
    pub spec_len: u32,
    pub batch: u32,
    pub scale: f32,
    pub scale_lo: f32,
    pub _pad1: u32,
    pub _pad2: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for RfftParams {}

/// Parameters for batched tiled 2D complex transpose (`rows x cols -> cols x rows`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TransposeParams {
    pub rows: u32,
    pub cols: u32,
    pub batch: u32,
    pub _pad: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` fields with no padding bytes.
unsafe impl MetalPod for TransposeParams {}

/// Parameters for batched GPU DCT-II / DCT-III / DST-II / DST-III pre/post kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DctParams {
    pub n: u32,
    pub spec_len: u32,
    pub batch: u32,
    pub flags: u32,
    pub scale0_hi: f32,
    pub scale0_lo: f32,
    pub scale_hi: f32,
    pub scale_lo: f32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for DctParams {}

/// Parameters for broadcast pointwise complex multiplication (`data[b * spec_len + k] *= kernel[k]`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CmulBroadcastParams {
    pub total: u32,
    pub spec_len: u32,
    pub conjugate: u32,
    pub _pad: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` fields with no padding bytes.
unsafe impl MetalPod for CmulBroadcastParams {}

/// Parameters for batched GPU STFT and Welch framing / windowing kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct StftFrameParams {
    pub signal_len: u32,
    pub win_len: u32,
    pub hop_len: u32,
    pub nfft: u32,
    pub pad_or_detrend: u32,
    pub num_frames: u32,
    pub batch: u32,
    pub _pad0: u32,
    pub inv_win_hi: f32,
    pub inv_win_lo: f32,
    pub _pad1: u32,
    pub _pad2: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for StftFrameParams {}

/// Parameters for batched GPU Welch power spectral accumulation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WelchAccumParams {
    pub nfft: u32,
    pub spec_len: u32,
    pub out_bins: u32,
    pub num_segments: u32,
    pub batch: u32,
    pub flags: u32,
    pub inv_scale_hi: f32,
    pub inv_scale_lo: f32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for WelchAccumParams {}

/// Parameters for batched GPU Harmonic Balance torus spectrum zero/scatter/gather kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TorusParams {
    pub num_tones: u32,
    pub spec_buf_len: u32,
    pub batch: u32,
    pub _pad0: u32,
    pub inv_s_hi: f32,
    pub inv_s_lo: f32,
    pub _pad1: u32,
    pub _pad2: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for TorusParams {}

/// Parameters for race-free bin-sorted 1D/2D/3D GPU NUFFT spreading, deconvolution, and
/// interpolation kernels (FP32 or ~48-bit double-single).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftParams {
    pub n0: u32,
    pub n1: u32,
    pub n2: u32,
    pub nf0: u32,
    pub nf1: u32,
    pub nf2: u32,
    pub nb0: u32,
    pub nb1: u32,
    pub nb2: u32,
    pub bin_size0: u32,
    pub bin_size1: u32,
    pub bin_size2: u32,
    pub num_points: u32,
    pub kernel_width: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub beta_hi: f32,
    pub beta_lo: f32,
    pub half_w_hi: f32,
    pub half_w_lo: f32,
    pub inv_half_w_hi: f32,
    pub inv_half_w_lo: f32,
    pub _pad2: u32,
    pub _pad3: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for NufftParams {}

/// Parameters for GPU batched Almost-Periodic Fourier Transform (`MetalApftPlan`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ApftParams {
    pub num_tones: u32,
    pub num_real: u32,
    pub num_samples: u32,
    pub batch: u32,
}
// SAFETY: `#[repr(C)]` struct of four `u32` fields with no padding bytes.
unsafe impl MetalPod for ApftParams {}

/// `OnceLock`-cached compiled Metal compute pipelines for `furrier-metal`.
pub(crate) struct MetalFftKernels {
    pub fft_tg_radix2_f32: Arc<MetalPipeline>,
    pub fft_tg_high_radix_f32: Arc<MetalPipeline>,
    pub fft_tg_mixed_f32: Arc<MetalPipeline>,
    pub stockham_r2_f32: Arc<MetalPipeline>,
    pub stockham_r3_f32: Arc<MetalPipeline>,
    pub stockham_r4_f32: Arc<MetalPipeline>,
    pub stockham_r5_f32: Arc<MetalPipeline>,
    pub stockham_r7_f32: Arc<MetalPipeline>,
    pub stockham_r8_f32: Arc<MetalPipeline>,
    pub scale_copy_f32: Arc<MetalPipeline>,
    pub four_step_twiddle_f32: Arc<MetalPipeline>,
    pub bluestein_prep_f32: Arc<MetalPipeline>,
    pub bluestein_mul_f32: Arc<MetalPipeline>,
    pub bluestein_finish_f32: Arc<MetalPipeline>,
    pub rfft_tg_even_f32: Arc<MetalPipeline>,
    pub irfft_tg_even_f32: Arc<MetalPipeline>,
    pub rfft_unpack_even_f32: Arc<MetalPipeline>,
    pub irfft_pack_even_f32: Arc<MetalPipeline>,
    pub real_to_complex_f32: Arc<MetalPipeline>,
    pub slice_spectrum_f32: Arc<MetalPipeline>,
    pub expand_hermitian_f32: Arc<MetalPipeline>,
    pub complex_to_real_f32: Arc<MetalPipeline>,
    pub transpose_2d_f32: Arc<MetalPipeline>,
    pub transpose_real_2d_f32: Arc<MetalPipeline>,
    pub dct1_reflect_f32: Arc<MetalPipeline>,
    pub dct1_extract_f32: Arc<MetalPipeline>,
    pub dst1_reflect_f32: Arc<MetalPipeline>,
    pub dst1_extract_f32: Arc<MetalPipeline>,
    pub dct2_reorder_f32: Arc<MetalPipeline>,
    pub dct2_post_f32: Arc<MetalPipeline>,
    pub dct3_pre_f32: Arc<MetalPipeline>,
    pub dct3_unreorder_f32: Arc<MetalPipeline>,
    pub dct4_even_pre_f32: Arc<MetalPipeline>,
    pub dct4_even_post_f32: Arc<MetalPipeline>,
    pub dct4_odd_pre_f32: Arc<MetalPipeline>,
    pub dct4_odd_post_f32: Arc<MetalPipeline>,
    pub cmul_broadcast_f32: Arc<MetalPipeline>,
    pub stft_frame_window_f32: Arc<MetalPipeline>,
    pub welch_frame_window_f32: Arc<MetalPipeline>,
    pub welch_power_accum_f32: Arc<MetalPipeline>,
    pub zero_complex_f32: Arc<MetalPipeline>,
    pub torus_scatter_f32: Arc<MetalPipeline>,
    pub torus_gather_f32: Arc<MetalPipeline>,
    pub nufft_spread_1d_f32: Arc<MetalPipeline>,
    pub nufft_deconv_extract_1d_f32: Arc<MetalPipeline>,
    pub nufft_deconv_pad_1d_f32: Arc<MetalPipeline>,
    pub nufft_interp_1d_f32: Arc<MetalPipeline>,
    pub nufft_spread_2d_f32: Arc<MetalPipeline>,
    pub nufft_deconv_extract_2d_f32: Arc<MetalPipeline>,
    pub nufft_deconv_pad_2d_f32: Arc<MetalPipeline>,
    pub nufft_interp_2d_f32: Arc<MetalPipeline>,
    pub nufft_spread_3d_f32: Arc<MetalPipeline>,
    pub nufft_deconv_extract_3d_f32: Arc<MetalPipeline>,
    pub nufft_deconv_pad_3d_f32: Arc<MetalPipeline>,
    pub nufft_interp_3d_f32: Arc<MetalPipeline>,

    pub fft_tg_radix2_ds: Arc<MetalPipeline>,
    pub fft_tg_high_radix_ds: Arc<MetalPipeline>,
    pub fft_tg_mixed_ds: Arc<MetalPipeline>,
    pub stockham_r2_ds: Arc<MetalPipeline>,
    pub stockham_r3_ds: Arc<MetalPipeline>,
    pub stockham_r4_ds: Arc<MetalPipeline>,
    pub stockham_r5_ds: Arc<MetalPipeline>,
    pub stockham_r7_ds: Arc<MetalPipeline>,
    pub stockham_r8_ds: Arc<MetalPipeline>,
    pub scale_copy_ds: Arc<MetalPipeline>,
    pub four_step_twiddle_ds: Arc<MetalPipeline>,
    pub bluestein_prep_ds: Arc<MetalPipeline>,
    pub bluestein_mul_ds: Arc<MetalPipeline>,
    pub bluestein_finish_ds: Arc<MetalPipeline>,
    pub transpose_2d_ds: Arc<MetalPipeline>,
    pub transpose_real_2d_ds: Arc<MetalPipeline>,
    pub rfft_tg_even_ds: Arc<MetalPipeline>,
    pub irfft_tg_even_ds: Arc<MetalPipeline>,
    pub rfft_unpack_even_ds: Arc<MetalPipeline>,
    pub irfft_pack_even_ds: Arc<MetalPipeline>,
    pub real_to_complex_ds: Arc<MetalPipeline>,
    pub slice_spectrum_ds: Arc<MetalPipeline>,
    pub expand_hermitian_ds: Arc<MetalPipeline>,
    pub complex_to_real_ds: Arc<MetalPipeline>,
    pub dct1_reflect_ds: Arc<MetalPipeline>,
    pub dct1_extract_ds: Arc<MetalPipeline>,
    pub dst1_reflect_ds: Arc<MetalPipeline>,
    pub dst1_extract_ds: Arc<MetalPipeline>,
    pub dct2_reorder_ds: Arc<MetalPipeline>,
    pub dct2_post_ds: Arc<MetalPipeline>,
    pub dct3_pre_ds: Arc<MetalPipeline>,
    pub dct3_unreorder_ds: Arc<MetalPipeline>,
    pub dct4_even_pre_ds: Arc<MetalPipeline>,
    pub dct4_even_post_ds: Arc<MetalPipeline>,
    pub dct4_odd_pre_ds: Arc<MetalPipeline>,
    pub dct4_odd_post_ds: Arc<MetalPipeline>,
    pub cmul_broadcast_ds: Arc<MetalPipeline>,
    pub stft_frame_window_ds: Arc<MetalPipeline>,
    pub welch_frame_window_ds: Arc<MetalPipeline>,
    pub welch_power_accum_ds: Arc<MetalPipeline>,
    pub zero_complex_ds: Arc<MetalPipeline>,
    pub torus_scatter_ds: Arc<MetalPipeline>,
    pub torus_gather_ds: Arc<MetalPipeline>,
    pub nufft_spread_1d_ds: Arc<MetalPipeline>,
    pub nufft_deconv_extract_1d_ds: Arc<MetalPipeline>,
    pub nufft_deconv_pad_1d_ds: Arc<MetalPipeline>,
    pub nufft_interp_1d_ds: Arc<MetalPipeline>,
    pub nufft_spread_2d_ds: Arc<MetalPipeline>,
    pub nufft_deconv_extract_2d_ds: Arc<MetalPipeline>,
    pub nufft_deconv_pad_2d_ds: Arc<MetalPipeline>,
    pub nufft_interp_2d_ds: Arc<MetalPipeline>,
    pub nufft_spread_3d_ds: Arc<MetalPipeline>,
    pub nufft_deconv_extract_3d_ds: Arc<MetalPipeline>,
    pub nufft_deconv_pad_3d_ds: Arc<MetalPipeline>,
    pub nufft_interp_3d_ds: Arc<MetalPipeline>,
    pub fft_tg_high_radix_f16: Arc<MetalPipeline>,
    pub rfft_tg_even_f16: Arc<MetalPipeline>,
    pub irfft_tg_even_f16: Arc<MetalPipeline>,
    pub apft_freq_to_time_f32: Arc<MetalPipeline>,
    pub apft_time_to_freq_f32: Arc<MetalPipeline>,
    pub apft_freq_to_time_ds: Arc<MetalPipeline>,
    pub apft_time_to_freq_ds: Arc<MetalPipeline>,
}

impl MetalFftKernels {
    pub fn global() -> Result<&'static Self, MetalError> {
        static KERNELS: OnceLock<Result<MetalFftKernels, MetalError>> = OnceLock::new();

        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };

        match KERNELS.get_or_init(|| Self::compile(ctx)) {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    fn compile(ctx: &MetalContext) -> Result<Self, MetalError> {
        let total_len = 64
            + DS_FLOAT2_MSL_HEADER.len()
            + SHADER_COMMON.len()
            + SHADER_STOCKHAM_F32.len()
            + SHADER_STOCKHAM_DS.len()
            + SHADER_TG_SRAM.len()
            + SHADER_BLUESTEIN.len()
            + SHADER_RFFT.len()
            + SHADER_TRANSPOSE.len()
            + SHADER_DCT_CONV.len()
            + SHADER_SPECTRAL.len()
            + SHADER_TORUS.len()
            + SHADER_NUFFT.len()
            + SHADER_FP16_APFT.len();

        let mut src = String::with_capacity(total_len);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(DS_FLOAT2_MSL_HEADER);
        src.push_str(SHADER_COMMON);
        src.push_str(SHADER_STOCKHAM_F32);
        src.push_str(SHADER_STOCKHAM_DS);
        src.push_str(SHADER_TG_SRAM);
        src.push_str(SHADER_BLUESTEIN);
        src.push_str(SHADER_RFFT);
        src.push_str(SHADER_TRANSPOSE);
        src.push_str(SHADER_DCT_CONV);
        src.push_str(SHADER_SPECTRAL);
        src.push_str(SHADER_TORUS);
        src.push_str(SHADER_NUFFT);
        src.push_str(SHADER_FP16_APFT);

        let names = [
            "fft_tg_radix2_f32",
            "fft_tg_high_radix_f32",
            "fft_tg_mixed_f32",
            "stockham_r2_f32",
            "stockham_r3_f32",
            "stockham_r4_f32",
            "stockham_r5_f32",
            "stockham_r7_f32",
            "stockham_r8_f32",
            "scale_copy_f32",
            "four_step_twiddle_f32",
            "bluestein_prep_f32",
            "bluestein_mul_f32",
            "bluestein_finish_f32",
            "rfft_tg_even_f32",
            "irfft_tg_even_f32",
            "rfft_unpack_even_f32",
            "irfft_pack_even_f32",
            "real_to_complex_f32",
            "slice_spectrum_f32",
            "expand_hermitian_f32",
            "complex_to_real_f32",
            "transpose_2d_f32",
            "transpose_real_2d_f32",
            "dct1_reflect_f32",
            "dct1_extract_f32",
            "dst1_reflect_f32",
            "dst1_extract_f32",
            "dct2_reorder_f32",
            "dct2_post_f32",
            "dct3_pre_f32",
            "dct3_unreorder_f32",
            "dct4_even_pre_f32",
            "dct4_even_post_f32",
            "dct4_odd_pre_f32",
            "dct4_odd_post_f32",
            "cmul_broadcast_f32",
            "stft_frame_window_f32",
            "welch_frame_window_f32",
            "welch_power_accum_f32",
            "zero_complex_f32",
            "torus_scatter_f32",
            "torus_gather_f32",
            "nufft_spread_1d_f32",
            "nufft_deconv_extract_1d_f32",
            "nufft_deconv_pad_1d_f32",
            "nufft_interp_1d_f32",
            "nufft_spread_2d_f32",
            "nufft_deconv_extract_2d_f32",
            "nufft_deconv_pad_2d_f32",
            "nufft_interp_2d_f32",
            "nufft_spread_3d_f32",
            "nufft_deconv_extract_3d_f32",
            "nufft_deconv_pad_3d_f32",
            "nufft_interp_3d_f32",
            "fft_tg_radix2_ds",
            "fft_tg_high_radix_ds",
            "fft_tg_mixed_ds",
            "stockham_r2_ds",
            "stockham_r3_ds",
            "stockham_r4_ds",
            "stockham_r5_ds",
            "stockham_r7_ds",
            "stockham_r8_ds",
            "scale_copy_ds",
            "four_step_twiddle_ds",
            "bluestein_prep_ds",
            "bluestein_mul_ds",
            "bluestein_finish_ds",
            "transpose_2d_ds",
            "transpose_real_2d_ds",
            "rfft_tg_even_ds",
            "irfft_tg_even_ds",
            "rfft_unpack_even_ds",
            "irfft_pack_even_ds",
            "real_to_complex_ds",
            "slice_spectrum_ds",
            "expand_hermitian_ds",
            "complex_to_real_ds",
            "dct1_reflect_ds",
            "dct1_extract_ds",
            "dst1_reflect_ds",
            "dst1_extract_ds",
            "dct2_reorder_ds",
            "dct2_post_ds",
            "dct3_pre_ds",
            "dct3_unreorder_ds",
            "dct4_even_pre_ds",
            "dct4_even_post_ds",
            "dct4_odd_pre_ds",
            "dct4_odd_post_ds",
            "cmul_broadcast_ds",
            "stft_frame_window_ds",
            "welch_frame_window_ds",
            "welch_power_accum_ds",
            "zero_complex_ds",
            "torus_scatter_ds",
            "torus_gather_ds",
            "nufft_spread_1d_ds",
            "nufft_deconv_extract_1d_ds",
            "nufft_deconv_pad_1d_ds",
            "nufft_interp_1d_ds",
            "nufft_spread_2d_ds",
            "nufft_deconv_extract_2d_ds",
            "nufft_deconv_pad_2d_ds",
            "nufft_interp_2d_ds",
            "nufft_spread_3d_ds",
            "nufft_deconv_extract_3d_ds",
            "nufft_deconv_pad_3d_ds",
            "nufft_interp_3d_ds",
            "fft_tg_high_radix_f16",
            "rfft_tg_even_f16",
            "irfft_tg_even_f16",
            "apft_freq_to_time_f32",
            "apft_time_to_freq_f32",
            "apft_freq_to_time_ds",
            "apft_time_to_freq_ds",
        ];

        // Compile with `fast_math = false` so Knuth/Dekker double-single transforms stay exact.
        let pipes =
            ctx.compile_library_kernels_with_options("furrier_metal_msl", &src, &names, false)?;

        let mut iter = pipes.into_iter();

        Ok(Self {
            fft_tg_radix2_f32: iter.next().unwrap(),
            fft_tg_high_radix_f32: iter.next().unwrap(),
            fft_tg_mixed_f32: iter.next().unwrap(),
            stockham_r2_f32: iter.next().unwrap(),
            stockham_r3_f32: iter.next().unwrap(),
            stockham_r4_f32: iter.next().unwrap(),
            stockham_r5_f32: iter.next().unwrap(),
            stockham_r7_f32: iter.next().unwrap(),
            stockham_r8_f32: iter.next().unwrap(),
            scale_copy_f32: iter.next().unwrap(),
            four_step_twiddle_f32: iter.next().unwrap(),
            bluestein_prep_f32: iter.next().unwrap(),
            bluestein_mul_f32: iter.next().unwrap(),
            bluestein_finish_f32: iter.next().unwrap(),
            rfft_tg_even_f32: iter.next().unwrap(),
            irfft_tg_even_f32: iter.next().unwrap(),
            rfft_unpack_even_f32: iter.next().unwrap(),
            irfft_pack_even_f32: iter.next().unwrap(),
            real_to_complex_f32: iter.next().unwrap(),
            slice_spectrum_f32: iter.next().unwrap(),
            expand_hermitian_f32: iter.next().unwrap(),
            complex_to_real_f32: iter.next().unwrap(),
            transpose_2d_f32: iter.next().unwrap(),
            transpose_real_2d_f32: iter.next().unwrap(),
            dct1_reflect_f32: iter.next().unwrap(),
            dct1_extract_f32: iter.next().unwrap(),
            dst1_reflect_f32: iter.next().unwrap(),
            dst1_extract_f32: iter.next().unwrap(),
            dct2_reorder_f32: iter.next().unwrap(),
            dct2_post_f32: iter.next().unwrap(),
            dct3_pre_f32: iter.next().unwrap(),
            dct3_unreorder_f32: iter.next().unwrap(),
            dct4_even_pre_f32: iter.next().unwrap(),
            dct4_even_post_f32: iter.next().unwrap(),
            dct4_odd_pre_f32: iter.next().unwrap(),
            dct4_odd_post_f32: iter.next().unwrap(),
            cmul_broadcast_f32: iter.next().unwrap(),
            stft_frame_window_f32: iter.next().unwrap(),
            welch_frame_window_f32: iter.next().unwrap(),
            welch_power_accum_f32: iter.next().unwrap(),
            zero_complex_f32: iter.next().unwrap(),
            torus_scatter_f32: iter.next().unwrap(),
            torus_gather_f32: iter.next().unwrap(),
            nufft_spread_1d_f32: iter.next().unwrap(),
            nufft_deconv_extract_1d_f32: iter.next().unwrap(),
            nufft_deconv_pad_1d_f32: iter.next().unwrap(),
            nufft_interp_1d_f32: iter.next().unwrap(),
            nufft_spread_2d_f32: iter.next().unwrap(),
            nufft_deconv_extract_2d_f32: iter.next().unwrap(),
            nufft_deconv_pad_2d_f32: iter.next().unwrap(),
            nufft_interp_2d_f32: iter.next().unwrap(),
            nufft_spread_3d_f32: iter.next().unwrap(),
            nufft_deconv_extract_3d_f32: iter.next().unwrap(),
            nufft_deconv_pad_3d_f32: iter.next().unwrap(),
            nufft_interp_3d_f32: iter.next().unwrap(),

            fft_tg_radix2_ds: iter.next().unwrap(),
            fft_tg_high_radix_ds: iter.next().unwrap(),
            fft_tg_mixed_ds: iter.next().unwrap(),
            stockham_r2_ds: iter.next().unwrap(),
            stockham_r3_ds: iter.next().unwrap(),
            stockham_r4_ds: iter.next().unwrap(),
            stockham_r5_ds: iter.next().unwrap(),
            stockham_r7_ds: iter.next().unwrap(),
            stockham_r8_ds: iter.next().unwrap(),
            scale_copy_ds: iter.next().unwrap(),
            four_step_twiddle_ds: iter.next().unwrap(),
            bluestein_prep_ds: iter.next().unwrap(),
            bluestein_mul_ds: iter.next().unwrap(),
            bluestein_finish_ds: iter.next().unwrap(),
            transpose_2d_ds: iter.next().unwrap(),
            transpose_real_2d_ds: iter.next().unwrap(),
            rfft_tg_even_ds: iter.next().unwrap(),
            irfft_tg_even_ds: iter.next().unwrap(),
            rfft_unpack_even_ds: iter.next().unwrap(),
            irfft_pack_even_ds: iter.next().unwrap(),
            real_to_complex_ds: iter.next().unwrap(),
            slice_spectrum_ds: iter.next().unwrap(),
            expand_hermitian_ds: iter.next().unwrap(),
            complex_to_real_ds: iter.next().unwrap(),
            dct1_reflect_ds: iter.next().unwrap(),
            dct1_extract_ds: iter.next().unwrap(),
            dst1_reflect_ds: iter.next().unwrap(),
            dst1_extract_ds: iter.next().unwrap(),
            dct2_reorder_ds: iter.next().unwrap(),
            dct2_post_ds: iter.next().unwrap(),
            dct3_pre_ds: iter.next().unwrap(),
            dct3_unreorder_ds: iter.next().unwrap(),
            dct4_even_pre_ds: iter.next().unwrap(),
            dct4_even_post_ds: iter.next().unwrap(),
            dct4_odd_pre_ds: iter.next().unwrap(),
            dct4_odd_post_ds: iter.next().unwrap(),
            cmul_broadcast_ds: iter.next().unwrap(),
            stft_frame_window_ds: iter.next().unwrap(),
            welch_frame_window_ds: iter.next().unwrap(),
            welch_power_accum_ds: iter.next().unwrap(),
            zero_complex_ds: iter.next().unwrap(),
            torus_scatter_ds: iter.next().unwrap(),
            torus_gather_ds: iter.next().unwrap(),
            nufft_spread_1d_ds: iter.next().unwrap(),
            nufft_deconv_extract_1d_ds: iter.next().unwrap(),
            nufft_deconv_pad_1d_ds: iter.next().unwrap(),
            nufft_interp_1d_ds: iter.next().unwrap(),
            nufft_spread_2d_ds: iter.next().unwrap(),
            nufft_deconv_extract_2d_ds: iter.next().unwrap(),
            nufft_deconv_pad_2d_ds: iter.next().unwrap(),
            nufft_interp_2d_ds: iter.next().unwrap(),
            nufft_spread_3d_ds: iter.next().unwrap(),
            nufft_deconv_extract_3d_ds: iter.next().unwrap(),
            nufft_deconv_pad_3d_ds: iter.next().unwrap(),
            nufft_interp_3d_ds: iter.next().unwrap(),
            fft_tg_high_radix_f16: iter.next().unwrap(),
            rfft_tg_even_f16: iter.next().unwrap(),
            irfft_tg_even_f16: iter.next().unwrap(),
            apft_freq_to_time_f32: iter.next().unwrap(),
            apft_time_to_freq_f32: iter.next().unwrap(),
            apft_freq_to_time_ds: iter.next().unwrap(),
            apft_time_to_freq_ds: iter.next().unwrap(),
        })
    }
}
