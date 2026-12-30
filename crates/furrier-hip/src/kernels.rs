//! Runtime-compiled, SHA-256-cached HIP kernel pipelines and `#[repr(C)]` parameter descriptors.
//!
//! All `unsafe impl HipPod` declarations and `HipFlight::launch` invocations are strictly
//! quarantined inside this crate module tree under `#![deny(unsafe_op_in_unsafe_fn)]`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{HipBuffer, HipCompileOptions, HipContext, HipError, HipPipeline, HipPod};

use crate::graph::DispatchTarget;
use crate::hip_src::{source_ds, source_f16, source_f32, source_f64, source_tcfft};

/// Maximum stages supported in a single-pass LDS mixed-radix FFT (`2^10 = 1024`, `8^3 * 4 = 2048`).
pub(crate) const MAX_LDS_MIXED_STAGES: usize = 10;

/// 32-bank conflict-free LDS padding matching `pad32(i)` in `hip_src.rs`.
#[inline]
pub(crate) const fn pad32(i: usize) -> usize {
    i + (i >> 5) + (i >> 10)
}

/// 16-element-aligned SoA LDS stride for `elems` logical elements.
#[inline]
pub(crate) const fn lds_padded_cap(elems: usize) -> usize {
    (pad32(elems) + 15) & !15
}

/// Resolved on-GPU numeric representation for a `furrier-hip` plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GpuPrecision {
    Fp32,
    DoubleSingle,
    Fp64,
}

impl GpuPrecision {
    #[inline]
    pub(crate) const fn complex_bytes(self) -> usize {
        match self {
            Self::Fp32 => 8,
            Self::DoubleSingle | Self::Fp64 => 16,
        }
    }

    #[inline]
    pub(crate) const fn real_bytes(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::DoubleSingle | Self::Fp64 => 8,
        }
    }

    #[inline]
    pub(crate) const fn lds_mixed_max_len(self) -> usize {
        // Ping-pong SoA pad32 LDS uses `lds_padded_cap(2 * N) * complex_bytes <= 34 KiB`.
        match self {
            Self::Fp32 => 2048,
            Self::DoubleSingle | Self::Fp64 => 1024,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct LdsMixedParams {
    pub n: u32,
    pub num_stages: u32,
    pub inverse: u32,
    pub batch: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
    pub radices: [u32; MAX_LDS_MIXED_STAGES],
    pub ms: [u32; MAX_LDS_MIXED_STAGES],
    pub qs: [u32; MAX_LDS_MIXED_STAGES],
    pub tw_offsets: [u32; MAX_LDS_MIXED_STAGES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wave32FftParams {
    pub n: u32,
    pub batch: u32,
    pub inverse: u32,
    pub p_cap: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FourStepPassParams {
    pub n1: u32,
    pub n2: u32,
    pub batch: u32,
    pub inverse: u32,
    pub p_cap: u32,
    pub need_scale: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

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

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FourStepTwiddleParams {
    pub total: u32,
    pub mat_len: u32,
    pub inverse: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaleCopyParams {
    pub count: u32,
    pub _pad0: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BluesteinParams {
    pub n: u32,
    pub m: u32,
    pub batch: u32,
    pub inverse: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RfftParams {
    pub n: u32,
    pub half_n: u32,
    pub spec_len: u32,
    pub batch: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RfftWave32Params {
    pub half_n: u32,
    pub spec_len: u32,
    pub batch: u32,
    pub p_cap: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TransposeParams {
    pub rows: u32,
    pub cols: u32,
    pub batch: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PointwiseMulParams {
    pub spec_len: u32,
    pub batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConvolveBlocksParams {
    pub sig_len: u32,
    pub full_len: u32,
    pub block_len: u32,
    pub fft_len: u32,
    pub num_blocks: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct IstftOverlapParams {
    pub target_len: u32,
    pub win_len: u32,
    pub hop_len: u32,
    pub nfft: u32,
    pub num_frames: u32,
    pub pad_left: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PsdAccumParams {
    pub spec_len: u32,
    pub num_segments: u32,
    pub one_sided: u32,
    pub nfft: u32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowFrameParams {
    pub sig_len: u32,
    pub seg_len: u32,
    pub hop_len: u32,
    pub nfft: u32,
    pub num_frames: u32,
    pub pad_left: u32,
    pub detrend_mode: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TorusToneMapEntry {
    pub pos_idx: u32,
    pub conj_idx: u32,
    pub kind: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TorusDenseScatterEntry {
    pub mode: u32,
    pub tone_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TorusMapParams {
    pub num_tones: u32,
    pub spec_buf_len: u32,
    pub batch: u32,
    pub _pad: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftDeconvParams {
    pub n_modes: u32,
    pub n_grid: u32,
    pub sign_pos: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftDeconv2dParams {
    pub m1: u32,
    pub m2: u32,
    pub g1: u32,
    pub g2: u32,
    pub sign_pos: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftInterp1dParams {
    pub n_pts: u32,
    pub n_grid: u32,
    pub width: u32,
    pub _pad: u32,
    pub beta: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftInterp2dParams {
    pub n_pts: u32,
    pub g1: u32,
    pub g2: u32,
    pub width: u32,
    pub beta: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftDeconv3dParams {
    pub m1: u32,
    pub m2: u32,
    pub m3: u32,
    pub g1: u32,
    pub g2: u32,
    pub g3: u32,
    pub sign_pos: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftInterp3dParams {
    pub n_pts: u32,
    pub g1: u32,
    pub g2: u32,
    pub g3: u32,
    pub width: u32,
    pub _pad: u32,
    pub beta: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ApftBatchParams {
    pub num_samples: u32,
    pub num_tones: u32,
    pub num_dof: u32,
    pub batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ZeroU32Params {
    pub count_u32: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ThreeStepP1Params {
    pub n1: u32,
    pub n2: u32,
    pub n3: u32,
    pub batch: u32,
    pub inverse: u32,
    pub p_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ThreeStepP2Params {
    pub n1: u32,
    pub n2: u32,
    pub n3: u32,
    pub batch: u32,
    pub inverse: u32,
    pub p_cap: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fft2dLdsParams {
    pub batch: u32,
    pub inverse: u32,
    pub p_cap: u32,
    pub need_scale: u32,
    pub scale_hi: f32,
    pub scale_lo: f32,
    pub scale_f64: f64,
}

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
    pub scale0_f64: f64,
    pub scale_f64: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChannelizerParams {
    pub num_channels: u32,
    pub taps_per_channel: u32,
    pub num_frames: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftBatched1dParams {
    pub n_pts: u32,
    pub n_grid: u32,
    pub width: u32,
    pub batch: u32,
    pub beta: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NufftDeconvBatchedParams {
    pub n_modes: u32,
    pub n_grid: u32,
    pub batch: u32,
    pub sign_pos: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TcFftParams {
    pub n: u32,
    pub batch: u32,
    pub inverse: u32,
    pub flags: u32,
    pub scale: f32,
    pub _pad0: u32,
}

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

// SAFETY: All parameter structs above are `#[repr(C)]`, `Copy`, and contain only `u32`/`f32`/`f64`
// scalars and arrays matching the exact HIP C++ struct definitions in `hip_src.rs` with zero padding.
unsafe impl HipPod for TcFftParams {}
unsafe impl HipPod for Conv2dOlsParams {}
unsafe impl HipPod for Conv3dOlsParams {}
unsafe impl HipPod for LdsMixedParams {}
unsafe impl HipPod for Wave32FftParams {}
unsafe impl HipPod for FourStepPassParams {}
unsafe impl HipPod for StockhamParams {}
unsafe impl HipPod for FourStepTwiddleParams {}
unsafe impl HipPod for ScaleCopyParams {}
unsafe impl HipPod for BluesteinParams {}
unsafe impl HipPod for RfftParams {}
unsafe impl HipPod for RfftWave32Params {}
unsafe impl HipPod for TransposeParams {}
unsafe impl HipPod for PointwiseMulParams {}
unsafe impl HipPod for ConvolveBlocksParams {}
unsafe impl HipPod for IstftOverlapParams {}
unsafe impl HipPod for PsdAccumParams {}
unsafe impl HipPod for WindowFrameParams {}
unsafe impl HipPod for TorusToneMapEntry {}
unsafe impl HipPod for TorusDenseScatterEntry {}
unsafe impl HipPod for TorusMapParams {}
unsafe impl HipPod for NufftDeconvParams {}
unsafe impl HipPod for NufftDeconv2dParams {}
unsafe impl HipPod for NufftInterp1dParams {}
unsafe impl HipPod for NufftInterp2dParams {}
unsafe impl HipPod for NufftDeconv3dParams {}
unsafe impl HipPod for NufftInterp3dParams {}
unsafe impl HipPod for ApftBatchParams {}
unsafe impl HipPod for ZeroU32Params {}
unsafe impl HipPod for ThreeStepP1Params {}
unsafe impl HipPod for ThreeStepP2Params {}
unsafe impl HipPod for Fft2dLdsParams {}
unsafe impl HipPod for DctParams {}
unsafe impl HipPod for ChannelizerParams {}
unsafe impl HipPod for NufftBatched1dParams {}
unsafe impl HipPod for NufftDeconvBatchedParams {}

/// Compiled HIP pipeline bundle for one precision (`FP32`, `ds_float2`, or native `FP64`).
pub(crate) struct PrecisionKernels {
    pub fft_w32_32: Arc<HipPipeline>,
    pub fft_w32_64: Arc<HipPipeline>,
    pub fft_w32_128: Arc<HipPipeline>,
    pub fft_w32_256: Arc<HipPipeline>,
    pub fft_w32_512: Arc<HipPipeline>,
    pub fft_w32_1024: Arc<HipPipeline>,
    pub fft_w32_2048: Arc<HipPipeline>,
    pub fft_w32_4096: Option<Arc<HipPipeline>>,
    pub fft_w32_8192: Option<Arc<HipPipeline>>,
    pub rfft_even_w32_32: Arc<HipPipeline>,
    pub rfft_even_w32_64: Arc<HipPipeline>,
    pub rfft_even_w32_128: Arc<HipPipeline>,
    pub rfft_even_w32_256: Arc<HipPipeline>,
    pub rfft_even_w32_512: Arc<HipPipeline>,
    pub rfft_even_w32_1024: Arc<HipPipeline>,
    pub rfft_even_w32_2048: Arc<HipPipeline>,
    pub rfft_even_w32_4096: Option<Arc<HipPipeline>>,
    pub irfft_even_w32_32: Arc<HipPipeline>,
    pub irfft_even_w32_64: Arc<HipPipeline>,
    pub irfft_even_w32_128: Arc<HipPipeline>,
    pub irfft_even_w32_256: Arc<HipPipeline>,
    pub irfft_even_w32_512: Arc<HipPipeline>,
    pub irfft_even_w32_1024: Arc<HipPipeline>,
    pub irfft_even_w32_2048: Arc<HipPipeline>,
    pub irfft_even_w32_4096: Option<Arc<HipPipeline>>,
    pub fft_fs_p1_64: Arc<HipPipeline>,
    pub fft_fs_p1_128: Arc<HipPipeline>,
    pub fft_fs_p1_256: Arc<HipPipeline>,
    pub fft_fs_p1_512: Arc<HipPipeline>,
    pub fft_fs_p2_32: Arc<HipPipeline>,
    pub fft_fs_p2_64: Arc<HipPipeline>,
    pub fft_fs_p2_128: Arc<HipPipeline>,
    pub fft_fs_p2_256: Arc<HipPipeline>,
    pub fft_fs_p2_512: Arc<HipPipeline>,
    pub fft_3step_p1_64: Arc<HipPipeline>,
    pub fft_3step_p1_128: Arc<HipPipeline>,
    pub fft_3step_p1_256: Arc<HipPipeline>,
    pub fft_3step_p2_64: Arc<HipPipeline>,
    pub fft_3step_p2_128: Arc<HipPipeline>,
    pub fft_2d_lds_32x32: Arc<HipPipeline>,
    pub fft_2d_lds_64x64: Option<Arc<HipPipeline>>,
    pub fft_lds_mixed: Arc<HipPipeline>,
    pub stockham_r2: Arc<HipPipeline>,
    pub stockham_r3: Arc<HipPipeline>,
    pub stockham_r4: Arc<HipPipeline>,
    pub stockham_r5: Arc<HipPipeline>,
    pub stockham_r7: Arc<HipPipeline>,
    pub stockham_r8: Arc<HipPipeline>,
    pub zero_u32: Arc<HipPipeline>,
    pub scale_copy: Arc<HipPipeline>,
    pub four_step_twiddle: Arc<HipPipeline>,
    pub transpose_2d: Arc<HipPipeline>,
    pub transpose_real_2d: Arc<HipPipeline>,
    pub bluestein_prep: Arc<HipPipeline>,
    pub bluestein_mul: Arc<HipPipeline>,
    pub bluestein_finish: Arc<HipPipeline>,
    pub rfft_unpack_even: Arc<HipPipeline>,
    pub irfft_pack_even: Arc<HipPipeline>,
    pub real_to_complex: Arc<HipPipeline>,
    pub slice_spectrum: Arc<HipPipeline>,
    pub expand_hermitian: Arc<HipPipeline>,
    pub complex_to_real: Arc<HipPipeline>,
    pub convolve_pointwise_mul: Arc<HipPipeline>,
    pub convolve_pad_blocks: Arc<HipPipeline>,
    pub convolve_overlap_add: Arc<HipPipeline>,
    pub conv2d_ols_gather: Arc<HipPipeline>,
    pub conv2d_ols_scatter: Arc<HipPipeline>,
    pub conv3d_ols_gather: Arc<HipPipeline>,
    pub conv3d_ols_scatter: Arc<HipPipeline>,
    pub stft_istft_overlap_add: Arc<HipPipeline>,
    pub psd_accum_real: Arc<HipPipeline>,
    pub window_frame_real: Arc<HipPipeline>,
    pub torus_scatter_dense: Arc<HipPipeline>,
    pub torus_gather_tones: Arc<HipPipeline>,
    pub nufft_double2_to_ds: Arc<HipPipeline>,
    pub nufft_spread_1d: Arc<HipPipeline>,
    pub nufft_spread_2d: Arc<HipPipeline>,
    pub nufft_spread_3d: Arc<HipPipeline>,
    pub nufft_deconvolve_1d: Arc<HipPipeline>,
    pub nufft_pad_deconvolve_1d: Arc<HipPipeline>,
    pub nufft_interp_1d: Arc<HipPipeline>,
    pub nufft_deconvolve_2d: Arc<HipPipeline>,
    pub nufft_pad_deconvolve_2d: Arc<HipPipeline>,
    pub nufft_interp_2d: Arc<HipPipeline>,
    pub nufft_deconvolve_3d: Arc<HipPipeline>,
    pub nufft_pad_deconvolve_3d: Arc<HipPipeline>,
    pub nufft_interp_3d: Arc<HipPipeline>,
    pub apft_inverse_batch: Arc<HipPipeline>,
    pub apft_forward_batch: Arc<HipPipeline>,
    pub dct1_reflect: Arc<HipPipeline>,
    pub dct1_extract: Arc<HipPipeline>,
    pub dst1_reflect: Arc<HipPipeline>,
    pub dst1_extract: Arc<HipPipeline>,
    pub dct2_reorder: Arc<HipPipeline>,
    pub dct2_post: Arc<HipPipeline>,
    pub dct3_pre: Arc<HipPipeline>,
    pub dct3_unreorder: Arc<HipPipeline>,
    pub dct4_even_pre: Arc<HipPipeline>,
    pub dct4_even_post: Arc<HipPipeline>,
    pub dct4_odd_pre: Arc<HipPipeline>,
    pub dct4_odd_post: Arc<HipPipeline>,
    pub czt_prep_real: Arc<HipPipeline>,
    pub channelizer_analyze_fir_complex: Arc<HipPipeline>,
    pub channelizer_analyze_fir_real: Arc<HipPipeline>,
    pub channelizer_synthesize_fir_complex: Arc<HipPipeline>,
    pub nufft_double2_to_ds_batched: Arc<HipPipeline>,
    pub nufft_spread_1d_batched: Arc<HipPipeline>,
    pub nufft_deconvolve_1d_batched: Arc<HipPipeline>,
    pub nufft_pad_deconvolve_1d_batched: Arc<HipPipeline>,
    pub nufft_interp_1d_batched: Arc<HipPipeline>,
}

/// Compiled HIP pipeline bundle for `FP16` (`half2` storage, `FP32` compute accumulation) FFTs.
pub(crate) struct Fp16Kernels {
    pub fft_f16_w32_32: Arc<HipPipeline>,
    pub fft_f16_w32_64: Arc<HipPipeline>,
    pub fft_f16_w32_128: Arc<HipPipeline>,
    pub fft_f16_w32_256: Arc<HipPipeline>,
    pub fft_f16_w32_512: Arc<HipPipeline>,
    pub fft_f16_w32_1024: Arc<HipPipeline>,
    pub fft_f16_w32_2048: Arc<HipPipeline>,
    pub fft_f16_w32_4096: Arc<HipPipeline>,
    pub fft_f16_w32_8192: Arc<HipPipeline>,
    pub fft_f16_lds_mixed: Arc<HipPipeline>,
    pub scale_copy_f16: Arc<HipPipeline>,
    pub transpose_2d_f16: Arc<HipPipeline>,
    pub rfft_f16_unpack_even: Arc<HipPipeline>,
    pub irfft_f16_pack_even: Arc<HipPipeline>,
    pub rfft_f16_real_to_complex: Arc<HipPipeline>,
    pub rfft_f16_slice_spectrum: Arc<HipPipeline>,
    pub rfft_f16_expand_hermitian: Arc<HipPipeline>,
    pub rfft_f16_complex_to_real: Arc<HipPipeline>,
}

/// Compiled RDNA 4 (`gfx1201`) `16x16x16` `FP16`/`BF16` WMMA radix-16 `tcFFT` pipelines.
pub(crate) struct TcFftKernels {
    pub tcfft_r16_16_f16: Arc<HipPipeline>,
    pub tcfft_r16_16_bf16: Arc<HipPipeline>,
    pub tcfft_r16_256_f16: Arc<HipPipeline>,
    pub tcfft_r16_256_bf16: Arc<HipPipeline>,
    pub tcfft_r16_4096_f16: Arc<HipPipeline>,
    pub tcfft_r16_4096_bf16: Arc<HipPipeline>,
}

static KERNELS_F32: OnceLock<Result<PrecisionKernels, HipError>> = OnceLock::new();
static KERNELS_DS: OnceLock<Result<PrecisionKernels, HipError>> = OnceLock::new();
static KERNELS_F64: OnceLock<Result<PrecisionKernels, HipError>> = OnceLock::new();
static KERNELS_F16: OnceLock<Result<Fp16Kernels, HipError>> = OnceLock::new();
static KERNELS_TCFFT: OnceLock<Result<TcFftKernels, HipError>> = OnceLock::new();

impl PrecisionKernels {
    /// Lazily compile (or load from SHA-256 disk HSACO cache) all FFT & DSP kernels for `prec`.
    pub(crate) fn for_precision(prec: GpuPrecision) -> Result<&'static Self, HipError> {
        let cell = match prec {
            GpuPrecision::Fp32 => &KERNELS_F32,
            GpuPrecision::DoubleSingle => &KERNELS_DS,
            GpuPrecision::Fp64 => &KERNELS_F64,
        };
        let res = cell.get_or_init(|| Self::compile(prec));
        res.as_ref().map_err(Clone::clone)
    }

    fn compile(prec: GpuPrecision) -> Result<Self, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let is_rdna4 = ctx.info().is_rdna4();
        let (label, src, base_opts, has_f32_extra) = match prec {
            GpuPrecision::Fp32 => (
                "furrier_hip_f32_v11",
                source_f32(),
                HipCompileOptions::fast_math(),
                true,
            ),
            GpuPrecision::DoubleSingle => (
                "furrier_hip_ds_v8",
                source_ds(),
                HipCompileOptions::strict_ieee(),
                false,
            ),
            GpuPrecision::Fp64 => (
                "furrier_hip_f64_v8",
                source_f64(),
                HipCompileOptions::fast_math(),
                false,
            ),
        };
        let opts = if is_rdna4 {
            base_opts
                .with_flag("-DFURRIER_GFX12=1")
                .with_flag("-mllvm")
                .with_flag("-amdgpu-enable-vopd=true")
        } else {
            base_opts
        };

        let mut names = vec![
            "fft_w32_32",
            "fft_w32_64",
            "fft_w32_128",
            "fft_w32_256",
            "fft_w32_512",
            "fft_w32_1024",
            "fft_w32_2048",
            "rfft_even_w32_32",
            "rfft_even_w32_64",
            "rfft_even_w32_128",
            "rfft_even_w32_256",
            "rfft_even_w32_512",
            "rfft_even_w32_1024",
            "rfft_even_w32_2048",
            "irfft_even_w32_32",
            "irfft_even_w32_64",
            "irfft_even_w32_128",
            "irfft_even_w32_256",
            "irfft_even_w32_512",
            "irfft_even_w32_1024",
            "irfft_even_w32_2048",
            "fft_fs_p1_64",
            "fft_fs_p1_128",
            "fft_fs_p1_256",
            "fft_fs_p1_512",
            "fft_fs_p2_32",
            "fft_fs_p2_64",
            "fft_fs_p2_128",
            "fft_fs_p2_256",
            "fft_fs_p2_512",
            "fft_3step_p1_64",
            "fft_3step_p1_128",
            "fft_3step_p1_256",
            "fft_3step_p2_64",
            "fft_3step_p2_128",
            "fft_2d_lds_32x32",
            "fft_lds_mixed",
            "stockham_r2",
            "stockham_r3",
            "stockham_r4",
            "stockham_r5",
            "stockham_r7",
            "stockham_r8",
            "zero_u32",
            "scale_copy",
            "four_step_twiddle",
            "transpose_2d",
            "transpose_real_2d",
            "bluestein_prep",
            "bluestein_mul",
            "bluestein_finish",
            "rfft_unpack_even",
            "irfft_pack_even",
            "real_to_complex",
            "slice_spectrum",
            "expand_hermitian",
            "complex_to_real",
            "convolve_pointwise_mul",
            "convolve_pad_blocks",
            "convolve_overlap_add",
            "conv2d_ols_gather",
            "conv2d_ols_scatter",
            "conv3d_ols_gather",
            "conv3d_ols_scatter",
            "stft_istft_overlap_add",
            "psd_accum_real",
            "window_frame_real",
            "torus_scatter_dense",
            "torus_gather_tones",
            "nufft_double2_to_ds",
            "nufft_spread_1d",
            "nufft_spread_2d",
            "nufft_spread_3d",
            "nufft_deconvolve_1d",
            "nufft_pad_deconvolve_1d",
            "nufft_interp_1d",
            "nufft_deconvolve_2d",
            "nufft_pad_deconvolve_2d",
            "nufft_interp_2d",
            "nufft_deconvolve_3d",
            "nufft_pad_deconvolve_3d",
            "nufft_interp_3d",
            "apft_inverse_batch",
            "apft_forward_batch",
            "dct1_reflect",
            "dct1_extract",
            "dst1_reflect",
            "dst1_extract",
            "dct2_reorder",
            "dct2_post",
            "dct3_pre",
            "dct3_unreorder",
            "dct4_even_pre",
            "dct4_even_post",
            "dct4_odd_pre",
            "dct4_odd_post",
            "czt_prep_real",
            "channelizer_analyze_fir_complex",
            "channelizer_analyze_fir_real",
            "channelizer_synthesize_fir_complex",
            "nufft_double2_to_ds_batched",
            "nufft_spread_1d_batched",
            "nufft_deconvolve_1d_batched",
            "nufft_pad_deconvolve_1d_batched",
            "nufft_interp_1d_batched",
            "fft_w32_4096",
            "rfft_even_w32_4096",
            "irfft_even_w32_4096",
        ];
        if has_f32_extra {
            names.push("fft_w32_8192");
            names.push("fft_2d_lds_64x64");
        }

        let mut iter = ctx
            .compile_module_kernels(label, &src, &names, &opts)?
            .into_iter();

        let fft_w32_32 = iter.next().expect("fft_w32_32");
        let fft_w32_64 = iter.next().expect("fft_w32_64");
        let fft_w32_128 = iter.next().expect("fft_w32_128");
        let fft_w32_256 = iter.next().expect("fft_w32_256");
        let fft_w32_512 = iter.next().expect("fft_w32_512");
        let fft_w32_1024 = iter.next().expect("fft_w32_1024");
        let fft_w32_2048 = iter.next().expect("fft_w32_2048");
        let rfft_even_w32_32 = iter.next().expect("rfft_even_w32_32");
        let rfft_even_w32_64 = iter.next().expect("rfft_even_w32_64");
        let rfft_even_w32_128 = iter.next().expect("rfft_even_w32_128");
        let rfft_even_w32_256 = iter.next().expect("rfft_even_w32_256");
        let rfft_even_w32_512 = iter.next().expect("rfft_even_w32_512");
        let rfft_even_w32_1024 = iter.next().expect("rfft_even_w32_1024");
        let rfft_even_w32_2048 = iter.next().expect("rfft_even_w32_2048");
        let irfft_even_w32_32 = iter.next().expect("irfft_even_w32_32");
        let irfft_even_w32_64 = iter.next().expect("irfft_even_w32_64");
        let irfft_even_w32_128 = iter.next().expect("irfft_even_w32_128");
        let irfft_even_w32_256 = iter.next().expect("irfft_even_w32_256");
        let irfft_even_w32_512 = iter.next().expect("irfft_even_w32_512");
        let irfft_even_w32_1024 = iter.next().expect("irfft_even_w32_1024");
        let irfft_even_w32_2048 = iter.next().expect("irfft_even_w32_2048");
        let fft_fs_p1_64 = iter.next().expect("fft_fs_p1_64");
        let fft_fs_p1_128 = iter.next().expect("fft_fs_p1_128");
        let fft_fs_p1_256 = iter.next().expect("fft_fs_p1_256");
        let fft_fs_p1_512 = iter.next().expect("fft_fs_p1_512");
        let fft_fs_p2_32 = iter.next().expect("fft_fs_p2_32");
        let fft_fs_p2_64 = iter.next().expect("fft_fs_p2_64");
        let fft_fs_p2_128 = iter.next().expect("fft_fs_p2_128");
        let fft_fs_p2_256 = iter.next().expect("fft_fs_p2_256");
        let fft_fs_p2_512 = iter.next().expect("fft_fs_p2_512");
        let fft_3step_p1_64 = iter.next().expect("fft_3step_p1_64");
        let fft_3step_p1_128 = iter.next().expect("fft_3step_p1_128");
        let fft_3step_p1_256 = iter.next().expect("fft_3step_p1_256");
        let fft_3step_p2_64 = iter.next().expect("fft_3step_p2_64");
        let fft_3step_p2_128 = iter.next().expect("fft_3step_p2_128");
        let fft_2d_lds_32x32 = iter.next().expect("fft_2d_lds_32x32");
        let fft_lds_mixed = iter.next().expect("fft_lds_mixed");
        let stockham_r2 = iter.next().expect("stockham_r2");
        let stockham_r3 = iter.next().expect("stockham_r3");
        let stockham_r4 = iter.next().expect("stockham_r4");
        let stockham_r5 = iter.next().expect("stockham_r5");
        let stockham_r7 = iter.next().expect("stockham_r7");
        let stockham_r8 = iter.next().expect("stockham_r8");
        let zero_u32 = iter.next().expect("zero_u32");
        let scale_copy = iter.next().expect("scale_copy");
        let four_step_twiddle = iter.next().expect("four_step_twiddle");
        let transpose_2d = iter.next().expect("transpose_2d");
        let transpose_real_2d = iter.next().expect("transpose_real_2d");
        let bluestein_prep = iter.next().expect("bluestein_prep");
        let bluestein_mul = iter.next().expect("bluestein_mul");
        let bluestein_finish = iter.next().expect("bluestein_finish");
        let rfft_unpack_even = iter.next().expect("rfft_unpack_even");
        let irfft_pack_even = iter.next().expect("irfft_pack_even");
        let real_to_complex = iter.next().expect("real_to_complex");
        let slice_spectrum = iter.next().expect("slice_spectrum");
        let expand_hermitian = iter.next().expect("expand_hermitian");
        let complex_to_real = iter.next().expect("complex_to_real");
        let convolve_pointwise_mul = iter.next().expect("convolve_pointwise_mul");
        let convolve_pad_blocks = iter.next().expect("convolve_pad_blocks");
        let convolve_overlap_add = iter.next().expect("convolve_overlap_add");
        let conv2d_ols_gather = iter.next().expect("conv2d_ols_gather");
        let conv2d_ols_scatter = iter.next().expect("conv2d_ols_scatter");
        let conv3d_ols_gather = iter.next().expect("conv3d_ols_gather");
        let conv3d_ols_scatter = iter.next().expect("conv3d_ols_scatter");
        let stft_istft_overlap_add = iter.next().expect("stft_istft_overlap_add");
        let psd_accum_real = iter.next().expect("psd_accum_real");
        let window_frame_real = iter.next().expect("window_frame_real");
        let torus_scatter_dense = iter.next().expect("torus_scatter_dense");
        let torus_gather_tones = iter.next().expect("torus_gather_tones");
        let nufft_double2_to_ds = iter.next().expect("nufft_double2_to_ds");
        let nufft_spread_1d = iter.next().expect("nufft_spread_1d");
        let nufft_spread_2d = iter.next().expect("nufft_spread_2d");
        let nufft_spread_3d = iter.next().expect("nufft_spread_3d");
        let nufft_deconvolve_1d = iter.next().expect("nufft_deconvolve_1d");
        let nufft_pad_deconvolve_1d = iter.next().expect("nufft_pad_deconvolve_1d");
        let nufft_interp_1d = iter.next().expect("nufft_interp_1d");
        let nufft_deconvolve_2d = iter.next().expect("nufft_deconvolve_2d");
        let nufft_pad_deconvolve_2d = iter.next().expect("nufft_pad_deconvolve_2d");
        let nufft_interp_2d = iter.next().expect("nufft_interp_2d");
        let nufft_deconvolve_3d = iter.next().expect("nufft_deconvolve_3d");
        let nufft_pad_deconvolve_3d = iter.next().expect("nufft_pad_deconvolve_3d");
        let nufft_interp_3d = iter.next().expect("nufft_interp_3d");
        let apft_inverse_batch = iter.next().expect("apft_inverse_batch");
        let apft_forward_batch = iter.next().expect("apft_forward_batch");
        let dct1_reflect = iter.next().expect("dct1_reflect");
        let dct1_extract = iter.next().expect("dct1_extract");
        let dst1_reflect = iter.next().expect("dst1_reflect");
        let dst1_extract = iter.next().expect("dst1_extract");
        let dct2_reorder = iter.next().expect("dct2_reorder");
        let dct2_post = iter.next().expect("dct2_post");
        let dct3_pre = iter.next().expect("dct3_pre");
        let dct3_unreorder = iter.next().expect("dct3_unreorder");
        let dct4_even_pre = iter.next().expect("dct4_even_pre");
        let dct4_even_post = iter.next().expect("dct4_even_post");
        let dct4_odd_pre = iter.next().expect("dct4_odd_pre");
        let dct4_odd_post = iter.next().expect("dct4_odd_post");
        let czt_prep_real = iter.next().expect("czt_prep_real");
        let channelizer_analyze_fir_complex = iter.next().expect("channelizer_analyze_fir_complex");
        let channelizer_analyze_fir_real = iter.next().expect("channelizer_analyze_fir_real");
        let channelizer_synthesize_fir_complex =
            iter.next().expect("channelizer_synthesize_fir_complex");
        let nufft_double2_to_ds_batched = iter.next().expect("nufft_double2_to_ds_batched");
        let nufft_spread_1d_batched = iter.next().expect("nufft_spread_1d_batched");
        let nufft_deconvolve_1d_batched = iter.next().expect("nufft_deconvolve_1d_batched");
        let nufft_pad_deconvolve_1d_batched = iter.next().expect("nufft_pad_deconvolve_1d_batched");
        let nufft_interp_1d_batched = iter.next().expect("nufft_interp_1d_batched");
        let fft_w32_4096 = Some(iter.next().expect("fft_w32_4096"));
        let rfft_even_w32_4096 = Some(iter.next().expect("rfft_even_w32_4096"));
        let irfft_even_w32_4096 = Some(iter.next().expect("irfft_even_w32_4096"));
        let (fft_w32_8192, fft_2d_lds_64x64) = if has_f32_extra {
            (
                Some(iter.next().expect("fft_w32_8192")),
                Some(iter.next().expect("fft_2d_lds_64x64")),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            fft_w32_32,
            fft_w32_64,
            fft_w32_128,
            fft_w32_256,
            fft_w32_512,
            fft_w32_1024,
            fft_w32_2048,
            fft_w32_4096,
            fft_w32_8192,
            rfft_even_w32_32,
            rfft_even_w32_64,
            rfft_even_w32_128,
            rfft_even_w32_256,
            rfft_even_w32_512,
            rfft_even_w32_1024,
            rfft_even_w32_2048,
            rfft_even_w32_4096,
            irfft_even_w32_32,
            irfft_even_w32_64,
            irfft_even_w32_128,
            irfft_even_w32_256,
            irfft_even_w32_512,
            irfft_even_w32_1024,
            irfft_even_w32_2048,
            irfft_even_w32_4096,
            fft_fs_p1_64,
            fft_fs_p1_128,
            fft_fs_p1_256,
            fft_fs_p1_512,
            fft_fs_p2_32,
            fft_fs_p2_64,
            fft_fs_p2_128,
            fft_fs_p2_256,
            fft_fs_p2_512,
            fft_3step_p1_64,
            fft_3step_p1_128,
            fft_3step_p1_256,
            fft_3step_p2_64,
            fft_3step_p2_128,
            fft_2d_lds_32x32,
            fft_2d_lds_64x64,
            fft_lds_mixed,
            stockham_r2,
            stockham_r3,
            stockham_r4,
            stockham_r5,
            stockham_r7,
            stockham_r8,
            zero_u32,
            scale_copy,
            four_step_twiddle,
            transpose_2d,
            transpose_real_2d,
            bluestein_prep,
            bluestein_mul,
            bluestein_finish,
            rfft_unpack_even,
            irfft_pack_even,
            real_to_complex,
            slice_spectrum,
            expand_hermitian,
            complex_to_real,
            convolve_pointwise_mul,
            convolve_pad_blocks,
            convolve_overlap_add,
            conv2d_ols_gather,
            conv2d_ols_scatter,
            conv3d_ols_gather,
            conv3d_ols_scatter,
            stft_istft_overlap_add,
            psd_accum_real,
            window_frame_real,
            torus_scatter_dense,
            torus_gather_tones,
            nufft_double2_to_ds,
            nufft_spread_1d,
            nufft_spread_2d,
            nufft_spread_3d,
            nufft_deconvolve_1d,
            nufft_pad_deconvolve_1d,
            nufft_interp_1d,
            nufft_deconvolve_2d,
            nufft_pad_deconvolve_2d,
            nufft_interp_2d,
            nufft_deconvolve_3d,
            nufft_pad_deconvolve_3d,
            nufft_interp_3d,
            apft_inverse_batch,
            apft_forward_batch,
            dct1_reflect,
            dct1_extract,
            dst1_reflect,
            dst1_extract,
            dct2_reorder,
            dct2_post,
            dct3_pre,
            dct3_unreorder,
            dct4_even_pre,
            dct4_even_post,
            dct4_odd_pre,
            dct4_odd_post,
            czt_prep_real,
            channelizer_analyze_fir_complex,
            channelizer_analyze_fir_real,
            channelizer_synthesize_fir_complex,
            nufft_double2_to_ds_batched,
            nufft_spread_1d_batched,
            nufft_deconvolve_1d_batched,
            nufft_pad_deconvolve_1d_batched,
            nufft_interp_1d_batched,
        })
    }
}

impl Fp16Kernels {
    /// Lazily compile (or load from SHA-256 disk HSACO cache) all FP16 FFT kernels.
    pub(crate) fn global() -> Result<&'static Self, HipError> {
        let res = KERNELS_F16.get_or_init(Self::compile);
        res.as_ref().map_err(Clone::clone)
    }

    fn compile() -> Result<Self, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let src = source_f16();
        let names = [
            "fft_f16_w32_32",
            "fft_f16_w32_64",
            "fft_f16_w32_128",
            "fft_f16_w32_256",
            "fft_f16_w32_512",
            "fft_f16_w32_1024",
            "fft_f16_w32_2048",
            "fft_f16_w32_4096",
            "fft_f16_w32_8192",
            "fft_f16_lds_mixed",
            "scale_copy_f16",
            "transpose_2d_f16",
            "rfft_f16_unpack_even",
            "irfft_f16_pack_even",
            "rfft_f16_real_to_complex",
            "rfft_f16_slice_spectrum",
            "rfft_f16_expand_hermitian",
            "rfft_f16_complex_to_real",
        ];
        let base_opts = HipCompileOptions::fast_math();
        let opts = if ctx.info().is_rdna4() {
            base_opts
                .with_flag("-DFURRIER_GFX12=1")
                .with_flag("-mllvm")
                .with_flag("-amdgpu-enable-vopd=true")
        } else {
            base_opts
        };
        let mut iter = ctx
            .compile_module_kernels("furrier_hip_f16_v7", &src, &names, &opts)?
            .into_iter();
        Ok(Self {
            fft_f16_w32_32: iter.next().expect("fft_f16_w32_32"),
            fft_f16_w32_64: iter.next().expect("fft_f16_w32_64"),
            fft_f16_w32_128: iter.next().expect("fft_f16_w32_128"),
            fft_f16_w32_256: iter.next().expect("fft_f16_w32_256"),
            fft_f16_w32_512: iter.next().expect("fft_f16_w32_512"),
            fft_f16_w32_1024: iter.next().expect("fft_f16_w32_1024"),
            fft_f16_w32_2048: iter.next().expect("fft_f16_w32_2048"),
            fft_f16_w32_4096: iter.next().expect("fft_f16_w32_4096"),
            fft_f16_w32_8192: iter.next().expect("fft_f16_w32_8192"),
            fft_f16_lds_mixed: iter.next().expect("fft_f16_lds_mixed"),
            scale_copy_f16: iter.next().expect("scale_copy_f16"),
            transpose_2d_f16: iter.next().expect("transpose_2d_f16"),
            rfft_f16_unpack_even: iter.next().expect("rfft_f16_unpack_even"),
            irfft_f16_pack_even: iter.next().expect("irfft_f16_pack_even"),
            rfft_f16_real_to_complex: iter.next().expect("rfft_f16_real_to_complex"),
            rfft_f16_slice_spectrum: iter.next().expect("rfft_f16_slice_spectrum"),
            rfft_f16_expand_hermitian: iter.next().expect("rfft_f16_expand_hermitian"),
            rfft_f16_complex_to_real: iter.next().expect("rfft_f16_complex_to_real"),
        })
    }
}

impl TcFftKernels {
    /// Lazily compile (or load from SHA-256 disk HSACO cache) all radix-16 WMMA `tcFFT` kernels.
    pub(crate) fn global() -> Result<&'static Self, HipError> {
        let res = KERNELS_TCFFT.get_or_init(Self::compile);
        res.as_ref().map_err(Clone::clone)
    }

    fn compile() -> Result<Self, HipError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        let src = source_tcfft();
        let names = [
            "tcfft_r16_16_f16",
            "tcfft_r16_16_bf16",
            "tcfft_r16_256_f16",
            "tcfft_r16_256_bf16",
            "tcfft_r16_4096_f16",
            "tcfft_r16_4096_bf16",
        ];
        let base_opts = HipCompileOptions::fast_math();
        let opts = if ctx.info().is_rdna4() {
            base_opts.with_flag("-DFURRIER_GFX12=1")
        } else {
            base_opts
        };
        let mut iter = ctx
            .compile_module_kernels("furrier_hip_tcfft_v1", &src, &names, &opts)?
            .into_iter();
        Ok(Self {
            tcfft_r16_16_f16: iter.next().expect("tcfft_r16_16_f16"),
            tcfft_r16_16_bf16: iter.next().expect("tcfft_r16_16_bf16"),
            tcfft_r16_256_f16: iter.next().expect("tcfft_r16_256_f16"),
            tcfft_r16_256_bf16: iter.next().expect("tcfft_r16_256_bf16"),
            tcfft_r16_4096_f16: iter.next().expect("tcfft_r16_4096_f16"),
            tcfft_r16_4096_bf16: iter.next().expect("tcfft_r16_4096_bf16"),
        })
    }
}

/// Enqueue a GPU zero-fill of `byte_len` bytes (must be multiple of 4) on `target` via `zero_u32`.
///
/// # Safety
/// Caller must ensure `buf` at `offset` covers `byte_len` bytes and remains alive until completion.
pub(crate) unsafe fn encode_zero_bytes(
    target: &mut DispatchTarget<'_>,
    kernels: &PrecisionKernels,
    buf: &HipBuffer,
    offset: usize,
    byte_len: usize,
) -> Result<(), HipError> {
    if byte_len == 0 {
        return Ok(());
    }
    let count_u32 = byte_len.div_ceil(4);
    let params = ZeroU32Params {
        count_u32: u32::try_from(count_u32).map_err(|_| HipError::InvalidArgument {
            message: "HIP zero_u32 count exceeds u32".into(),
        })?,
        _pad: 0,
    };
    // SAFETY: Caller guarantees buffer capacity and lifetime.
    unsafe { target.launch_1d(&kernels.zero_u32, &[(buf, offset)], &params, count_u32) }
}
