//! Runtime-compiled, SHA-256-cached HIP kernel pipelines and `#[repr(C)]` parameter descriptors.
//!
//! All `unsafe impl HipPod` declarations and `HipFlight::launch` invocations are strictly
//! quarantined inside this crate module tree under `#![deny(unsafe_op_in_unsafe_fn)]`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, OnceLock};

use cauldrun_hip::{
    Dim3, HipBuffer, HipCompileOptions, HipContext, HipError, HipFlight, HipKernelArgs,
    HipPipeline, HipPod,
};

use crate::hip_src::{source_ds, source_f32, source_f64};

/// Maximum stages supported in a single-pass LDS mixed-radix FFT (`2^10 = 1024`, `8^3 * 4 = 2048`).
pub(crate) const MAX_LDS_MIXED_STAGES: usize = 10;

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
        // Ping-pong LDS uses `2 * N * complex_bytes <= 32 KiB`, allowing 2 workgroups/CU on 64 KiB LDS.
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

// SAFETY: All parameter structs above are `#[repr(C)]`, `Copy`, and contain only `u32`/`f32`/`f64`
// scalars and arrays matching the exact HIP C++ struct definitions in `hip_src.rs`.
unsafe impl HipPod for LdsMixedParams {}
unsafe impl HipPod for StockhamParams {}
unsafe impl HipPod for FourStepTwiddleParams {}
unsafe impl HipPod for ScaleCopyParams {}
unsafe impl HipPod for BluesteinParams {}
unsafe impl HipPod for RfftParams {}
unsafe impl HipPod for TransposeParams {}
unsafe impl HipPod for PointwiseMulParams {}
unsafe impl HipPod for PsdAccumParams {}
unsafe impl HipPod for WindowFrameParams {}
unsafe impl HipPod for NufftDeconvParams {}
unsafe impl HipPod for NufftDeconv2dParams {}
unsafe impl HipPod for NufftInterp1dParams {}
unsafe impl HipPod for NufftInterp2dParams {}
unsafe impl HipPod for NufftDeconv3dParams {}
unsafe impl HipPod for NufftInterp3dParams {}
unsafe impl HipPod for ApftBatchParams {}

/// Compiled HIP pipeline bundle for one precision (`FP32`, `ds_float2`, or native `FP64`).
pub(crate) struct PrecisionKernels {
    pub fft_lds_mixed: Arc<HipPipeline>,
    pub stockham_r2: Arc<HipPipeline>,
    pub stockham_r3: Arc<HipPipeline>,
    pub stockham_r4: Arc<HipPipeline>,
    pub stockham_r5: Arc<HipPipeline>,
    pub stockham_r7: Arc<HipPipeline>,
    pub stockham_r8: Arc<HipPipeline>,
    pub scale_copy: Arc<HipPipeline>,
    pub four_step_twiddle: Arc<HipPipeline>,
    pub transpose_2d: Arc<HipPipeline>,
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
    pub psd_accum_real: Arc<HipPipeline>,
    pub window_frame_real: Arc<HipPipeline>,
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
}

static KERNELS_F32: OnceLock<Result<PrecisionKernels, HipError>> = OnceLock::new();
static KERNELS_DS: OnceLock<Result<PrecisionKernels, HipError>> = OnceLock::new();
static KERNELS_F64: OnceLock<Result<PrecisionKernels, HipError>> = OnceLock::new();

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
        let (label, src, opts) = match prec {
            GpuPrecision::Fp32 => (
                "furrier_hip_f32",
                source_f32(),
                HipCompileOptions::fast_math(),
            ),
            GpuPrecision::DoubleSingle => (
                "furrier_hip_ds",
                source_ds(),
                HipCompileOptions::strict_ieee(),
            ),
            GpuPrecision::Fp64 => (
                "furrier_hip_f64",
                source_f64(),
                HipCompileOptions::fast_math(),
            ),
        };

        let names = [
            "fft_lds_mixed",
            "stockham_r2",
            "stockham_r3",
            "stockham_r4",
            "stockham_r5",
            "stockham_r7",
            "stockham_r8",
            "scale_copy",
            "four_step_twiddle",
            "transpose_2d",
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
            "psd_accum_real",
            "window_frame_real",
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
        ];
        let mut iter = ctx
            .compile_module_kernels(label, &src, &names, &opts)?
            .into_iter();

        Ok(Self {
            fft_lds_mixed: iter.next().expect("fft_lds_mixed"),
            stockham_r2: iter.next().expect("stockham_r2"),
            stockham_r3: iter.next().expect("stockham_r3"),
            stockham_r4: iter.next().expect("stockham_r4"),
            stockham_r5: iter.next().expect("stockham_r5"),
            stockham_r7: iter.next().expect("stockham_r7"),
            stockham_r8: iter.next().expect("stockham_r8"),
            scale_copy: iter.next().expect("scale_copy"),
            four_step_twiddle: iter.next().expect("four_step_twiddle"),
            transpose_2d: iter.next().expect("transpose_2d"),
            bluestein_prep: iter.next().expect("bluestein_prep"),
            bluestein_mul: iter.next().expect("bluestein_mul"),
            bluestein_finish: iter.next().expect("bluestein_finish"),
            rfft_unpack_even: iter.next().expect("rfft_unpack_even"),
            irfft_pack_even: iter.next().expect("irfft_pack_even"),
            real_to_complex: iter.next().expect("real_to_complex"),
            slice_spectrum: iter.next().expect("slice_spectrum"),
            expand_hermitian: iter.next().expect("expand_hermitian"),
            complex_to_real: iter.next().expect("complex_to_real"),
            convolve_pointwise_mul: iter.next().expect("convolve_pointwise_mul"),
            psd_accum_real: iter.next().expect("psd_accum_real"),
            window_frame_real: iter.next().expect("window_frame_real"),
            nufft_deconvolve_1d: iter.next().expect("nufft_deconvolve_1d"),
            nufft_pad_deconvolve_1d: iter.next().expect("nufft_pad_deconvolve_1d"),
            nufft_interp_1d: iter.next().expect("nufft_interp_1d"),
            nufft_deconvolve_2d: iter.next().expect("nufft_deconvolve_2d"),
            nufft_pad_deconvolve_2d: iter.next().expect("nufft_pad_deconvolve_2d"),
            nufft_interp_2d: iter.next().expect("nufft_interp_2d"),
            nufft_deconvolve_3d: iter.next().expect("nufft_deconvolve_3d"),
            nufft_pad_deconvolve_3d: iter.next().expect("nufft_pad_deconvolve_3d"),
            nufft_interp_3d: iter.next().expect("nufft_interp_3d"),
            apft_inverse_batch: iter.next().expect("apft_inverse_batch"),
            apft_forward_batch: iter.next().expect("apft_forward_batch"),
        })
    }
}

/// Launch a 1D kernel with `total_threads` global threads and `(bufs, param)` arguments.
///
/// # Safety
/// Caller must ensure every bound buffer covers all indices accessed by the kernel up to
/// `total_threads`, and that all buffers remain alive until `flight.synchronize()`.
pub(crate) unsafe fn launch_1d<P: HipPod>(
    flight: &HipFlight,
    pipeline: &HipPipeline,
    buffers: &[(&HipBuffer, usize)],
    param: &P,
    total_threads: usize,
) -> Result<(), HipError> {
    if total_threads == 0 {
        return Ok(());
    }
    let total_u32 = u32::try_from(total_threads).map_err(|_| HipError::InvalidArgument {
        message: "HIP 1D dispatch thread count exceeds u32".into(),
    })?;
    let mut args = HipKernelArgs::with_capacity(buffers.len() + 1);
    for &(buf, off) in buffers {
        if off == 0 {
            args.push_buffer(buf);
        } else {
            args.push_buffer_offset(buf, off)?;
        }
    }
    args.push_pod(param);
    let block_x = pipeline.recommended_1d_block_size(total_threads);
    let grid = Dim3::grid_1d_for(total_u32, block_x);
    let block = Dim3::new_1d(block_x);
    // SAFETY: Caller guarantees buffer bounds and lifetimes until stream synchronization.
    unsafe { flight.launch(pipeline, grid, block, 0, &args) }
}

/// Launch an explicit `(grid, block, shared_mem_bytes)` kernel with `(bufs, param)` arguments.
///
/// # Safety
/// Caller must ensure every bound buffer covers all accesses made by the kernel and remains
/// alive until `flight.synchronize()`.
pub(crate) unsafe fn launch_explicit<P: HipPod>(
    flight: &HipFlight,
    pipeline: &HipPipeline,
    buffers: &[(&HipBuffer, usize)],
    param: &P,
    grid: Dim3,
    block: Dim3,
    shared_mem_bytes: usize,
) -> Result<(), HipError> {
    let smem_u32 = u32::try_from(shared_mem_bytes).map_err(|_| HipError::InvalidArgument {
        message: "HIP dynamic shared memory exceeds u32".into(),
    })?;
    let mut args = HipKernelArgs::with_capacity(buffers.len() + 1);
    for &(buf, off) in buffers {
        if off == 0 {
            args.push_buffer(buf);
        } else {
            args.push_buffer_offset(buf, off)?;
        }
    }
    args.push_pod(param);
    // SAFETY: Caller guarantees buffer bounds and lifetimes until stream synchronization.
    unsafe { flight.launch(pipeline, grid, block, smem_u32, &args) }
}
