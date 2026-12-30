//! `OnceLock`-cached MSL compute kernel library for FP32 and double-single (`~48`-bit) GPU FFTs.

#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_metal::{
    DS_FLOAT2_MSL_HEADER, MetalBufferBinding, MetalComputeGraph, MetalContext, MetalDispatchSpec,
    MetalError, MetalPipeline, MetalPod, MtlSize,
};

const SHADER_COMMON: &str = include_str!("../shaders/common.metal");
const SHADER_STOCKHAM_F32: &str = include_str!("../shaders/stockham_f32.metal");
const SHADER_STOCKHAM_DS: &str = include_str!("../shaders/stockham_ds.metal");
const SHADER_TG_SRAM: &str = include_str!("../shaders/tg_sram.metal");
const SHADER_BLUESTEIN: &str = include_str!("../shaders/bluestein.metal");
const SHADER_RFFT: &str = include_str!("../shaders/rfft.metal");
const SHADER_CONV_SRAM: &str = include_str!("../shaders/conv_sram.metal");
const SHADER_TRANSPOSE: &str = include_str!("../shaders/transpose.metal");
const SHADER_DCT_CONV: &str = include_str!("../shaders/dct_conv.metal");
const SHADER_SPECTRAL: &str = include_str!("../shaders/spectral.metal");
const SHADER_TORUS: &str = include_str!("../shaders/torus.metal");
const SHADER_NUFFT: &str = include_str!("../shaders/nufft.metal");
const SHADER_FP16_APFT: &str = include_str!("../shaders/fp16_and_apft.metal");
const SHADER_BF16: &str = include_str!("../shaders/bf16.metal");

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

/// Parameters for multi-FFT-per-threadgroup batched radix-2 SRAM FFT (`2 <= N <= 64`, 128 threads/TG).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TgRadix2BatchedParams {
    pub n: u32,
    pub log2_n: u32,
    pub inverse: u32,
    pub batch: u32,
    pub ffts_per_tg: u32,
    pub _pad0: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` with no padding bytes.
unsafe impl MetalPod for TgRadix2BatchedParams {}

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
    pub batch: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub ffts_per_tg: u32,
    pub sram_stride: u32,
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
    pub batch: u32,
    pub _pad1: u32,
    pub beta_hi: f32,
    pub beta_lo: f32,
    pub half_w_hi: f32,
    pub half_w_lo: f32,
    pub inv_half_w_hi: f32,
    pub inv_half_w_lo: f32,
    pub inv_h_hi: f32,
    pub inv_h_lo: f32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for NufftParams {}

/// Parameters for GPU exclusive prefix-sum bin-offset scans in GPU-resident NUFFT bucketing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftScanParams {
    pub count: u32,
    pub num_blocks: u32,
    pub write_total: u32,
    pub _pad0: u32,
}
// SAFETY: `#[repr(C)]` struct of four `u32` fields with no padding bytes.
unsafe impl MetalPod for NufftScanParams {}

/// Parameters for GPU polyphase analysis/synthesis filterbank FIR stages (`MetalChannelizer`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChannelizerParams {
    pub num_channels: u32,
    pub taps_per_channel: u32,
    pub num_frames: u32,
    pub _pad0: u32,
}
// SAFETY: `#[repr(C)]` struct of four `u32` fields with no padding bytes.
unsafe impl MetalPod for ChannelizerParams {}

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

/// Parameters for single-pass fused threadgroup-SRAM 1D convolution and overlap-add.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv1dTgParams {
    pub half_n: u32,
    pub log2_half: u32,
    pub num_stages: u32,
    pub src_len: u32,
    pub src_stride: u32,
    pub total_src: u32,
    pub out_len: u32,
    pub out_stride: u32,
    pub total_out: u32,
    pub flags: u32,
    pub frame_offset: u32,
    pub frame_step: u32,
    pub inv_n_hi: f32,
    pub inv_n_lo: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub radices: [u32; MAX_TG_HIGH_RADIX_STAGES],
    pub _pad2: u32,
    pub _pad3: u32,
}
// SAFETY: `#[repr(C)]` struct of `u32` and `f32` fields with no padding bytes.
unsafe impl MetalPod for Conv1dTgParams {}

/// Parameters for 2D tiled overlap-save gather and scatter kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv2dOlsParams {
    pub in_rows: u32,
    pub in_cols: u32,
    pub out_rows: u32,
    pub out_cols: u32,
    pub k_rows: u32,
    pub k_cols: u32,
    pub tile_h: u32,
    pub tile_w: u32,
    pub valid_h: u32,
    pub valid_w: u32,
    pub tiles_y: u32,
    pub tiles_x: u32,
    pub out_y0: u32,
    pub out_x0: u32,
    pub batch: u32,
    pub _pad0: u32,
}
// SAFETY: `#[repr(C)]` struct of sixteen `u32` fields with no padding bytes.
unsafe impl MetalPod for Conv2dOlsParams {}

/// Parameters for 3D tiled overlap-save gather and scatter kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv3dOlsParams {
    pub in_d0: u32,
    pub in_d1: u32,
    pub in_d2: u32,
    pub out_d0: u32,
    pub out_d1: u32,
    pub out_d2: u32,
    pub k_d0: u32,
    pub k_d1: u32,
    pub k_d2: u32,
    pub tile_d0: u32,
    pub tile_d1: u32,
    pub tile_d2: u32,
    pub valid_d0: u32,
    pub valid_d1: u32,
    pub valid_d2: u32,
    pub tiles_0: u32,
    pub tiles_1: u32,
    pub tiles_2: u32,
    pub out_z0: u32,
    pub out_y0: u32,
    pub out_x0: u32,
    pub batch: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}
// SAFETY: `#[repr(C)]` struct of twenty-four `u32` fields with no padding bytes.
unsafe impl MetalPod for Conv3dOlsParams {}

/// Parameters for GPU zero-fill pass (`zero_real_{f32,ds}`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ZeroFillParams {
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}
// SAFETY: `#[repr(C)]` struct of four `u32` fields with no padding bytes.
unsafe impl MetalPod for ZeroFillParams {}

/// Parameters for streaming `BF16 <-> FP32` complex conversion kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bf16ConvertParams {
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}
// SAFETY: `#[repr(C)]` struct of four `u32` fields with no padding bytes.
unsafe impl MetalPod for Bf16ConvertParams {}

/// Core FFT/RFFT/Bluestein/transpose compute pipelines for one precision (`f32` or `ds`).
pub(crate) struct CoreKernels {
    pub fft_tg_radix2: Arc<MetalPipeline>,
    pub fft_tg_radix2_batched: Arc<MetalPipeline>,
    pub fft_tg_high_radix: Arc<MetalPipeline>,
    pub fft_tg_mixed: Arc<MetalPipeline>,
    pub fft_tg_mixed_batched: Arc<MetalPipeline>,
    pub stockham_r2: Arc<MetalPipeline>,
    pub stockham_r3: Arc<MetalPipeline>,
    pub stockham_r4: Arc<MetalPipeline>,
    pub stockham_r5: Arc<MetalPipeline>,
    pub stockham_r7: Arc<MetalPipeline>,
    pub stockham_r8: Arc<MetalPipeline>,
    pub scale_copy: Arc<MetalPipeline>,
    pub four_step_twiddle: Arc<MetalPipeline>,
    pub bluestein_prep: Arc<MetalPipeline>,
    pub bluestein_mul: Arc<MetalPipeline>,
    pub bluestein_finish: Arc<MetalPipeline>,
    pub rfft_tg_even: Arc<MetalPipeline>,
    pub irfft_tg_even: Arc<MetalPipeline>,
    pub rfft_unpack_even: Arc<MetalPipeline>,
    pub irfft_pack_even: Arc<MetalPipeline>,
    pub real_to_complex: Arc<MetalPipeline>,
    pub slice_spectrum: Arc<MetalPipeline>,
    pub expand_hermitian: Arc<MetalPipeline>,
    pub complex_to_real: Arc<MetalPipeline>,
    pub transpose_2d: Arc<MetalPipeline>,
    pub transpose_real_2d: Arc<MetalPipeline>,
    pub conv1d_tg_fused: Arc<MetalPipeline>,
    pub conv1d_tg_ola: Arc<MetalPipeline>,
    pub zero_real: Arc<MetalPipeline>,
    pub conv2d_ols_gather: Arc<MetalPipeline>,
    pub conv2d_ols_scatter: Arc<MetalPipeline>,
    pub conv3d_ols_gather: Arc<MetalPipeline>,
    pub conv3d_ols_scatter: Arc<MetalPipeline>,
}

/// Specialty DCT/DST, convolution, STFT/Welch, torus, NUFFT, and APFT pipelines for one precision.
pub(crate) struct ExtraKernels {
    pub dct1_reflect: Arc<MetalPipeline>,
    pub dct1_extract: Arc<MetalPipeline>,
    pub dst1_reflect: Arc<MetalPipeline>,
    pub dst1_extract: Arc<MetalPipeline>,
    pub dct2_reorder: Arc<MetalPipeline>,
    pub dct2_post: Arc<MetalPipeline>,
    pub dct3_pre: Arc<MetalPipeline>,
    pub dct3_unreorder: Arc<MetalPipeline>,
    pub dct4_even_pre: Arc<MetalPipeline>,
    pub dct4_even_post: Arc<MetalPipeline>,
    pub dct4_odd_pre: Arc<MetalPipeline>,
    pub dct4_odd_post: Arc<MetalPipeline>,
    pub cmul_broadcast: Arc<MetalPipeline>,
    pub stft_frame_window: Arc<MetalPipeline>,
    pub welch_frame_window: Arc<MetalPipeline>,
    pub welch_power_accum: Arc<MetalPipeline>,
    pub torus_scatter_dense: Arc<MetalPipeline>,
    pub torus_gather: Arc<MetalPipeline>,
    pub nufft_spread_1d: Arc<MetalPipeline>,
    pub nufft_spread_1d_indexed: Arc<MetalPipeline>,
    pub nufft_deconv_extract_1d: Arc<MetalPipeline>,
    pub nufft_deconv_pad_1d: Arc<MetalPipeline>,
    pub nufft_interp_1d: Arc<MetalPipeline>,
    pub nufft_spread_2d: Arc<MetalPipeline>,
    pub nufft_deconv_extract_2d: Arc<MetalPipeline>,
    pub nufft_deconv_pad_2d: Arc<MetalPipeline>,
    pub nufft_interp_2d: Arc<MetalPipeline>,
    pub nufft_spread_3d: Arc<MetalPipeline>,
    pub nufft_deconv_extract_3d: Arc<MetalPipeline>,
    pub nufft_deconv_pad_3d: Arc<MetalPipeline>,
    pub nufft_interp_3d: Arc<MetalPipeline>,
    pub apft_freq_to_time: Arc<MetalPipeline>,
    pub apft_time_to_freq: Arc<MetalPipeline>,
    pub nufft_zero_u32: Arc<MetalPipeline>,
    pub nufft_scan_blocks: Arc<MetalPipeline>,
    pub nufft_scan_add_offsets: Arc<MetalPipeline>,
    pub nufft_fold_only_1d: Arc<MetalPipeline>,
    pub nufft_fold_histogram_1d: Arc<MetalPipeline>,
    pub nufft_scatter_1d: Arc<MetalPipeline>,
    pub nufft_spread_1d_batched: Arc<MetalPipeline>,
    pub nufft_deconv_extract_1d_batched: Arc<MetalPipeline>,
    pub nufft_deconv_pad_1d_batched: Arc<MetalPipeline>,
    pub nufft_interp_1d_batched: Arc<MetalPipeline>,
    pub czt_prep_real: Arc<MetalPipeline>,
    pub channelizer_analyze_fir_complex: Arc<MetalPipeline>,
    pub channelizer_analyze_fir_real: Arc<MetalPipeline>,
    pub channelizer_synthesize_fir_complex: Arc<MetalPipeline>,
}

/// FP16 (`half2`) threadgroup-SRAM FFT, fused RFFT/IRFFT, transpose, and scale-copy pipelines.
pub(crate) struct Fp16Kernels {
    pub fft_tg_high_radix_f16: Arc<MetalPipeline>,
    pub rfft_tg_even_f16: Arc<MetalPipeline>,
    pub irfft_tg_even_f16: Arc<MetalPipeline>,
    pub transpose_2d_f16: Arc<MetalPipeline>,
    pub scale_copy_f16: Arc<MetalPipeline>,
}

/// BF16 (`ushort2`) storage + FP32 compute threadgroup-SRAM FFT and streaming conversion pipelines.
pub(crate) struct Bf16Kernels {
    pub fft_tg_high_radix_bf16: Arc<MetalPipeline>,
    pub bf16_to_f32_complex: Arc<MetalPipeline>,
    pub f32_to_bf16_complex: Arc<MetalPipeline>,
}

/// Lazily-compiled `OnceLock`-cached Metal compute libraries split by precision and domain:
/// - FP32 and FP16 libraries compile with `fast_math = true` for full FMA and SFU throughput.
/// - Double-single (`~48`-bit) libraries compile with `fast_math = false` to preserve exact
///   Knuth/Dekker error-free transformations.
pub(crate) struct MetalFftKernels {
    ctx: &'static MetalContext,
    core_f32: OnceLock<Result<CoreKernels, MetalError>>,
    core_ds: OnceLock<Result<CoreKernels, MetalError>>,
    extra_f32: OnceLock<Result<ExtraKernels, MetalError>>,
    extra_ds: OnceLock<Result<ExtraKernels, MetalError>>,
    fp16: OnceLock<Result<Fp16Kernels, MetalError>>,
    bf16: OnceLock<Result<Bf16Kernels, MetalError>>,
    icb_supported: OnceLock<bool>,
}

impl MetalFftKernels {
    pub fn global() -> Result<&'static Self, MetalError> {
        static KERNELS: OnceLock<MetalFftKernels> = OnceLock::new();

        let Some(ctx) = MetalContext::global() else {
            return Err(MetalError::Unavailable);
        };

        Ok(KERNELS.get_or_init(|| Self {
            ctx,
            core_f32: OnceLock::new(),
            core_ds: OnceLock::new(),
            extra_f32: OnceLock::new(),
            extra_ds: OnceLock::new(),
            fp16: OnceLock::new(),
            bf16: OnceLock::new(),
            icb_supported: OnceLock::new(),
        }))
    }

    /// Probe once on live Metal hardware whether `MetalComputeGraph` pre-encodes into an
    /// `MTLIndirectCommandBuffer` using uniform-slab buffer bindings.
    pub fn supports_icb(&'static self) -> bool {
        *self.icb_supported.get_or_init(|| {
            let Ok(core) = self.core(false) else {
                return false;
            };
            let Ok(dummy_io) = self.ctx.alloc_shared::<[f32; 2]>(4) else {
                return false;
            };
            let Ok(mut param_buf) = self.ctx.alloc_shared_bytes(256) else {
                return false;
            };
            let params = ScaleCopyParams {
                count: 4,
                scale_hi: 1.0,
                scale_lo: 0.0,
                _pad: 0,
            };
            let p_bytes = unsafe {
                std::slice::from_raw_parts(
                    (&raw const params).cast::<u8>(),
                    std::mem::size_of::<ScaleCopyParams>(),
                )
            };
            param_buf.as_mut_slice::<u8>(256)[..p_bytes.len()].copy_from_slice(p_bytes);

            let bufs = [
                MetalBufferBinding::new(0, &dummy_io),
                MetalBufferBinding::new(1, &dummy_io),
                MetalBufferBinding::new(2, &param_buf),
            ];
            let spec = MetalDispatchSpec {
                pipeline: &core.scale_copy,
                buffers: &bufs,
                bytes: &[],
                threadgroup_mem: &[],
                dispatch_by_threadgroups: false,
                grid: MtlSize::new_1d(4),
                threadgroup: MtlSize::new_1d(4),
                memory_barrier: false,
            };

            // SAFETY: Valid 1-pass ICB capability probe; graph is dropped immediately without execution.
            unsafe { MetalComputeGraph::new(self.ctx, &[spec]) }
                .is_ok_and(|g| g.uses_indirect_command_buffer())
        })
    }

    pub fn core(&'static self, is_ds: bool) -> Result<&'static CoreKernels, MetalError> {
        let cell = if is_ds { &self.core_ds } else { &self.core_f32 };

        match cell.get_or_init(|| Self::compile_core(self.ctx, is_ds)) {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn extra(&'static self, is_ds: bool) -> Result<&'static ExtraKernels, MetalError> {
        let cell = if is_ds {
            &self.extra_ds
        } else {
            &self.extra_f32
        };

        match cell.get_or_init(|| Self::compile_extra(self.ctx, is_ds)) {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn fp16(&'static self) -> Result<&'static Fp16Kernels, MetalError> {
        match self.fp16.get_or_init(|| Self::compile_fp16(self.ctx)) {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    pub fn bf16(&'static self) -> Result<&'static Bf16Kernels, MetalError> {
        match self.bf16.get_or_init(|| Self::compile_bf16(self.ctx)) {
            Ok(k) => Ok(k),
            Err(e) => Err(e.clone()),
        }
    }

    #[inline]
    pub fn core_cached(&'static self, is_ds: bool) -> &'static CoreKernels {
        self.core(is_ds)
            .expect("Metal core FFT kernels compiled at plan creation")
    }

    #[inline]
    pub fn extra_cached(&'static self, is_ds: bool) -> &'static ExtraKernels {
        self.extra(is_ds)
            .expect("Metal specialty FFT kernels compiled at plan creation")
    }

    #[inline]
    pub fn fp16_cached(&'static self) -> &'static Fp16Kernels {
        self.fp16()
            .expect("Metal FP16 FFT kernels compiled at plan creation")
    }

    #[inline]
    pub fn bf16_cached(&'static self) -> &'static Bf16Kernels {
        self.bf16()
            .expect("Metal BF16 FFT kernels compiled at plan creation")
    }

    fn compile_core(ctx: &MetalContext, is_ds: bool) -> Result<CoreKernels, MetalError> {
        let total_len = 64
            + DS_FLOAT2_MSL_HEADER.len()
            + SHADER_COMMON.len()
            + SHADER_STOCKHAM_F32.len()
            + SHADER_STOCKHAM_DS.len()
            + SHADER_TG_SRAM.len()
            + SHADER_BLUESTEIN.len()
            + SHADER_RFFT.len()
            + SHADER_CONV_SRAM.len()
            + SHADER_TRANSPOSE.len();

        let mut src = String::with_capacity(total_len);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(DS_FLOAT2_MSL_HEADER);
        src.push_str(SHADER_COMMON);
        src.push_str(SHADER_STOCKHAM_F32);
        src.push_str(SHADER_STOCKHAM_DS);
        src.push_str(SHADER_TG_SRAM);
        src.push_str(SHADER_BLUESTEIN);
        src.push_str(SHADER_RFFT);
        src.push_str(SHADER_CONV_SRAM);
        src.push_str(SHADER_TRANSPOSE);

        let (lib_name, fast_math, names): (&str, bool, [&str; 33]) = if is_ds {
            (
                "furrier_metal_core_ds_v5",
                false,
                [
                    "fft_tg_radix2_ds",
                    "fft_tg_radix2_batched_ds",
                    "fft_tg_high_radix_ds",
                    "fft_tg_mixed_ds",
                    "fft_tg_mixed_batched_ds",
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
                    "rfft_tg_even_ds",
                    "irfft_tg_even_ds",
                    "rfft_unpack_even_ds",
                    "irfft_pack_even_ds",
                    "real_to_complex_ds",
                    "slice_spectrum_ds",
                    "expand_hermitian_ds",
                    "complex_to_real_ds",
                    "transpose_2d_ds",
                    "transpose_real_2d_ds",
                    "conv1d_tg_fused_ds",
                    "conv1d_tg_ola_ds",
                    "zero_real_ds",
                    "conv2d_ols_gather_ds",
                    "conv2d_ols_scatter_ds",
                    "conv3d_ols_gather_ds",
                    "conv3d_ols_scatter_ds",
                ],
            )
        } else {
            (
                "furrier_metal_core_f32_v5",
                true,
                [
                    "fft_tg_radix2_f32",
                    "fft_tg_radix2_batched_f32",
                    "fft_tg_high_radix_f32",
                    "fft_tg_mixed_f32",
                    "fft_tg_mixed_batched_f32",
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
                    "conv1d_tg_fused_f32",
                    "conv1d_tg_ola_f32",
                    "zero_real_f32",
                    "conv2d_ols_gather_f32",
                    "conv2d_ols_scatter_f32",
                    "conv3d_ols_gather_f32",
                    "conv3d_ols_scatter_f32",
                ],
            )
        };

        let pipes = ctx.compile_library_kernels_with_options(lib_name, &src, &names, fast_math)?;
        let mut iter = pipes.into_iter();

        Ok(CoreKernels {
            fft_tg_radix2: iter.next().unwrap(),
            fft_tg_radix2_batched: iter.next().unwrap(),
            fft_tg_high_radix: iter.next().unwrap(),
            fft_tg_mixed: iter.next().unwrap(),
            fft_tg_mixed_batched: iter.next().unwrap(),
            stockham_r2: iter.next().unwrap(),
            stockham_r3: iter.next().unwrap(),
            stockham_r4: iter.next().unwrap(),
            stockham_r5: iter.next().unwrap(),
            stockham_r7: iter.next().unwrap(),
            stockham_r8: iter.next().unwrap(),
            scale_copy: iter.next().unwrap(),
            four_step_twiddle: iter.next().unwrap(),
            bluestein_prep: iter.next().unwrap(),
            bluestein_mul: iter.next().unwrap(),
            bluestein_finish: iter.next().unwrap(),
            rfft_tg_even: iter.next().unwrap(),
            irfft_tg_even: iter.next().unwrap(),
            rfft_unpack_even: iter.next().unwrap(),
            irfft_pack_even: iter.next().unwrap(),
            real_to_complex: iter.next().unwrap(),
            slice_spectrum: iter.next().unwrap(),
            expand_hermitian: iter.next().unwrap(),
            complex_to_real: iter.next().unwrap(),
            transpose_2d: iter.next().unwrap(),
            transpose_real_2d: iter.next().unwrap(),
            conv1d_tg_fused: iter.next().unwrap(),
            conv1d_tg_ola: iter.next().unwrap(),
            zero_real: iter.next().unwrap(),
            conv2d_ols_gather: iter.next().unwrap(),
            conv2d_ols_scatter: iter.next().unwrap(),
            conv3d_ols_gather: iter.next().unwrap(),
            conv3d_ols_scatter: iter.next().unwrap(),
        })
    }

    fn compile_extra(ctx: &MetalContext, is_ds: bool) -> Result<ExtraKernels, MetalError> {
        let total_len = 64
            + DS_FLOAT2_MSL_HEADER.len()
            + SHADER_COMMON.len()
            + SHADER_STOCKHAM_F32.len()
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
        src.push_str(SHADER_DCT_CONV);
        src.push_str(SHADER_SPECTRAL);
        src.push_str(SHADER_TORUS);
        src.push_str(SHADER_NUFFT);
        src.push_str(SHADER_FP16_APFT);

        let (lib_name, fast_math, names): (&str, bool, [&str; 47]) = if is_ds {
            (
                "furrier_metal_extra_ds_v3",
                false,
                [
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
                    "torus_scatter_dense_ds",
                    "torus_gather_ds",
                    "nufft_spread_1d_ds",
                    "nufft_spread_1d_indexed_ds",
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
                    "apft_freq_to_time_ds",
                    "apft_time_to_freq_ds",
                    "nufft_zero_u32",
                    "nufft_scan_blocks",
                    "nufft_scan_add_offsets",
                    "nufft_fold_only_1d_ds",
                    "nufft_fold_histogram_1d_ds",
                    "nufft_scatter_1d_ds",
                    "nufft_spread_1d_batched_ds",
                    "nufft_deconv_extract_1d_batched_ds",
                    "nufft_deconv_pad_1d_batched_ds",
                    "nufft_interp_1d_batched_ds",
                    "czt_prep_real_ds",
                    "channelizer_analyze_fir_complex_ds",
                    "channelizer_analyze_fir_real_ds",
                    "channelizer_synthesize_fir_complex_ds",
                ],
            )
        } else {
            (
                "furrier_metal_extra_f32_v3",
                true,
                [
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
                    "torus_scatter_dense_f32",
                    "torus_gather_f32",
                    "nufft_spread_1d_f32",
                    "nufft_spread_1d_indexed_f32",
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
                    "apft_freq_to_time_f32",
                    "apft_time_to_freq_f32",
                    "nufft_zero_u32",
                    "nufft_scan_blocks",
                    "nufft_scan_add_offsets",
                    "nufft_fold_only_1d_f32",
                    "nufft_fold_histogram_1d_f32",
                    "nufft_scatter_1d_f32",
                    "nufft_spread_1d_batched_f32",
                    "nufft_deconv_extract_1d_batched_f32",
                    "nufft_deconv_pad_1d_batched_f32",
                    "nufft_interp_1d_batched_f32",
                    "czt_prep_real_f32",
                    "channelizer_analyze_fir_complex_f32",
                    "channelizer_analyze_fir_real_f32",
                    "channelizer_synthesize_fir_complex_f32",
                ],
            )
        };

        let pipes = ctx.compile_library_kernels_with_options(lib_name, &src, &names, fast_math)?;
        let mut iter = pipes.into_iter();

        Ok(ExtraKernels {
            dct1_reflect: iter.next().expect("dct1_reflect"),
            dct1_extract: iter.next().expect("dct1_extract"),
            dst1_reflect: iter.next().expect("dst1_reflect"),
            dst1_extract: iter.next().expect("dst1_extract"),
            dct2_reorder: iter.next().expect("dct2_reorder"),
            dct2_post: iter.next().expect("dct2_post"),
            dct3_pre: iter.next().expect("dct3_pre"),
            dct3_unreorder: iter.next().expect("dct3_unreorder"),
            dct4_even_pre: iter.next().expect("dct4_even_pre"),
            dct4_even_post: iter.next().expect("dct4_even_post"),
            dct4_odd_pre: iter.next().expect("dct4_odd_pre"),
            dct4_odd_post: iter.next().expect("dct4_odd_post"),
            cmul_broadcast: iter.next().expect("cmul_broadcast"),
            stft_frame_window: iter.next().expect("stft_frame_window"),
            welch_frame_window: iter.next().expect("welch_frame_window"),
            welch_power_accum: iter.next().expect("welch_power_accum"),
            torus_scatter_dense: iter.next().expect("torus_scatter_dense"),
            torus_gather: iter.next().expect("torus_gather"),
            nufft_spread_1d: iter.next().expect("nufft_spread_1d"),
            nufft_spread_1d_indexed: iter.next().expect("nufft_spread_1d_indexed"),
            nufft_deconv_extract_1d: iter.next().expect("nufft_deconv_extract_1d"),
            nufft_deconv_pad_1d: iter.next().expect("nufft_deconv_pad_1d"),
            nufft_interp_1d: iter.next().expect("nufft_interp_1d"),
            nufft_spread_2d: iter.next().expect("nufft_spread_2d"),
            nufft_deconv_extract_2d: iter.next().expect("nufft_deconv_extract_2d"),
            nufft_deconv_pad_2d: iter.next().expect("nufft_deconv_pad_2d"),
            nufft_interp_2d: iter.next().expect("nufft_interp_2d"),
            nufft_spread_3d: iter.next().expect("nufft_spread_3d"),
            nufft_deconv_extract_3d: iter.next().expect("nufft_deconv_extract_3d"),
            nufft_deconv_pad_3d: iter.next().expect("nufft_deconv_pad_3d"),
            nufft_interp_3d: iter.next().expect("nufft_interp_3d"),
            apft_freq_to_time: iter.next().expect("apft_freq_to_time"),
            apft_time_to_freq: iter.next().expect("apft_time_to_freq"),
            nufft_zero_u32: iter.next().expect("nufft_zero_u32"),
            nufft_scan_blocks: iter.next().expect("nufft_scan_blocks"),
            nufft_scan_add_offsets: iter.next().expect("nufft_scan_add_offsets"),
            nufft_fold_only_1d: iter.next().expect("nufft_fold_only_1d"),
            nufft_fold_histogram_1d: iter.next().expect("nufft_fold_histogram_1d"),
            nufft_scatter_1d: iter.next().expect("nufft_scatter_1d"),
            nufft_spread_1d_batched: iter.next().expect("nufft_spread_1d_batched"),
            nufft_deconv_extract_1d_batched: iter.next().expect("nufft_deconv_extract_1d_batched"),
            nufft_deconv_pad_1d_batched: iter.next().expect("nufft_deconv_pad_1d_batched"),
            nufft_interp_1d_batched: iter.next().expect("nufft_interp_1d_batched"),
            czt_prep_real: iter.next().expect("czt_prep_real"),
            channelizer_analyze_fir_complex: iter.next().expect("channelizer_analyze_fir_complex"),
            channelizer_analyze_fir_real: iter.next().expect("channelizer_analyze_fir_real"),
            channelizer_synthesize_fir_complex: iter
                .next()
                .expect("channelizer_synthesize_fir_complex"),
        })
    }

    fn compile_fp16(ctx: &MetalContext) -> Result<Fp16Kernels, MetalError> {
        let total_len = 64
            + DS_FLOAT2_MSL_HEADER.len()
            + SHADER_COMMON.len()
            + SHADER_STOCKHAM_F32.len()
            + SHADER_FP16_APFT.len();

        let mut src = String::with_capacity(total_len);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(DS_FLOAT2_MSL_HEADER);
        src.push_str(SHADER_COMMON);
        src.push_str(SHADER_STOCKHAM_F32);
        src.push_str(SHADER_FP16_APFT);

        let names = [
            "fft_tg_high_radix_f16",
            "rfft_tg_even_f16",
            "irfft_tg_even_f16",
            "transpose_2d_f16",
            "scale_copy_f16",
        ];

        let pipes =
            ctx.compile_library_kernels_with_options("furrier_metal_fp16_v2", &src, &names, true)?;
        let mut iter = pipes.into_iter();

        Ok(Fp16Kernels {
            fft_tg_high_radix_f16: iter.next().unwrap(),
            rfft_tg_even_f16: iter.next().unwrap(),
            irfft_tg_even_f16: iter.next().unwrap(),
            transpose_2d_f16: iter.next().unwrap(),
            scale_copy_f16: iter.next().unwrap(),
        })
    }

    fn compile_bf16(ctx: &MetalContext) -> Result<Bf16Kernels, MetalError> {
        let total_len = 64
            + DS_FLOAT2_MSL_HEADER.len()
            + SHADER_COMMON.len()
            + SHADER_STOCKHAM_F32.len()
            + SHADER_BF16.len();

        let mut src = String::with_capacity(total_len);
        src.push_str("#include <metal_stdlib>\n");
        src.push_str(DS_FLOAT2_MSL_HEADER);
        src.push_str(SHADER_COMMON);
        src.push_str(SHADER_STOCKHAM_F32);
        src.push_str(SHADER_BF16);

        let names = [
            "fft_tg_high_radix_bf16",
            "bf16_to_f32_complex",
            "f32_to_bf16_complex",
        ];

        let pipes =
            ctx.compile_library_kernels_with_options("furrier_metal_bf16_v1", &src, &names, true)?;
        let mut iter = pipes.into_iter();

        Ok(Bf16Kernels {
            fft_tg_high_radix_bf16: iter.next().unwrap(),
            bf16_to_f32_complex: iter.next().unwrap(),
            f32_to_bf16_complex: iter.next().unwrap(),
        })
    }
}
