#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod apft;
mod bf16;
mod channelizer;
mod conv;
mod conv2d;
mod conv3d;
mod czt;
mod dct;
mod fp16;
mod fp16_nd;
mod graph;
mod msl;
mod nufft;
mod plan1d;
mod plan2d;
mod plan3d;
mod rfft;
mod scalar;
mod spectral;
mod torus;
mod workspace;

pub use cauldrun_metal::{
    METAL_PAGE_ALIGN, MetalContext, MetalDispatchReceipt, MetalError, MetalFlight, MetalQueueKind,
    SharedMetalBuffer, ds_to_f64, f64_to_ds, metal_disabled_by_env,
};
pub use cauldrun_scheduler::{HardwareWisdom, JobPriority};

pub use apft::MetalApftPlan;
pub use bf16::{
    METAL_BF16_MAX_SRAM_FFT_LEN, MetalBf16FftPlan, download_bf16_shared, upload_bf16_shared,
};
pub use channelizer::MetalChannelizer;
pub use conv::MetalConvolver;
pub use conv2d::{MetalConvolve2DMode, MetalConvolver2D};
pub use conv3d::{MetalConvolve3DMode, MetalConvolver3D};
pub use czt::MetalCztPlan;
pub use dct::{MetalDctPlan, MetalDctPlan2D, MetalDstPlan, MetalDstPlan2D};
pub use fp16::{
    ComplexF16, METAL_FP16_MAX_FFT_LEN, METAL_FP16_MAX_RFFT_LEN, MetalFftPlanF16, MetalRfftPlanF16,
    f16_bits_to_f32, f32_to_f16_bits,
};
pub use fp16_nd::{MetalFftPlan2dF16, MetalFftPlan3dF16};
pub use graph::{
    GraphBuffer, GraphScratch, MetalFftGraph, PreparedMetalGraph, TransientAllocation,
    TransientBuffer, TransientMemoryPlan,
};
pub use nufft::{
    MetalNufftPlan1D, MetalNufftPlan2D, MetalNufftPlan3D, metal_nufft1d3,
    metal_nufft1d3_with_options, metal_nufft2d3, metal_nufft2d3_with_options, metal_nufft3d3,
    metal_nufft3d3_with_options,
};
pub use plan1d::MetalFftPlan;
pub use plan2d::{MetalFftPlan2D, MetalRfftPlan2D};
pub use plan3d::{MetalFftPlan3D, MetalRfftPlan3D};
pub use rfft::MetalRfftPlan;
pub use scalar::{
    MetalScalar, download_complex_shared, download_real_shared, upload_complex_shared,
    upload_real_shared,
};
pub use spectral::{MetalStftPlan, MetalWelchPlan};
pub use torus::{MetalTorusPlan, MetalTorusPlanNd, MetalTorusTruncation};
pub use workspace::MetalWorkspace;

/// Errors produced by `furrier-metal` GPU FFT plans.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MetalFftError {
    /// Underlying Metal device, compilation, allocation, or dispatch error.
    #[error(transparent)]
    Metal(#[from] MetalError),

    /// Core FFT plan or shape error.
    #[error(transparent)]
    Fft(#[from] furrier_core::FftError),

    /// Requested transform dimensions exceed 32-bit GPU kernel indexing limits.
    #[error("Metal FFT dimensions exceed u32 GPU index range")]
    ExceedsGpuLimit,

    /// Requested transform variant is not implemented on the Metal GPU backend.
    #[error("unsupported Metal transform: {message}")]
    UnsupportedTransform {
        /// Human-readable description of the unsupported transform variant.
        message: String,
    },
}

/// Load or calibrate a host [`HardwareWisdom`] profile tagged with the active Apple Metal device
/// identity (`device_name`, `has_unified_memory`).
///
/// When `path` is `Some`, checks/persists the atomic JSON calibration cache via
/// [`cauldrun_scheduler::load_or_calibrate_hardware_wisdom_with_gpu`]; when `path` is `None`,
/// uses [`cauldrun_scheduler::default_hardware_wisdom_path`] if available.
#[must_use]
pub fn calibrate_metal_hardware_wisdom(
    scheduler: &cauldrun_scheduler::WorkScheduler,
    path: Option<&std::path::Path>,
) -> HardwareWisdom {
    let (gpu_name, gpu_is_uma) = match MetalContext::global() {
        Some(ctx) => (ctx.device_name(), ctx.has_unified_memory()),
        None => ("none", false),
    };

    let default_path = if path.is_none() {
        cauldrun_scheduler::default_hardware_wisdom_path()
    } else {
        None
    };

    if let Some(p) = path.or(default_path.as_deref()) {
        cauldrun_scheduler::load_or_calibrate_hardware_wisdom_with_gpu(
            scheduler, p, gpu_name, gpu_is_uma,
        )
        .0
    } else {
        cauldrun_scheduler::calibrate_hardware_wisdom_with_gpu(scheduler, gpu_name, gpu_is_uma)
    }
}

/// Derive recommended `(f32_min_elements, f64_min_elements)` Metal GPU offload crossover
/// thresholds empirically from calibrated [`HardwareWisdom`] (`gpu_is_uma`, `stream_triad_gbps`,
/// `simd_peak_gflops`, `matrix_peak_gflops`, `has_sme2`, `gpu_crossover_flops`,
/// `gpu_crossover_bytes`).
#[must_use]
pub fn metal_crossover_from_wisdom(wisdom: &HardwareWisdom) -> (usize, usize) {
    let fp = &wisdom.fingerprint;
    let triad_gbps = if wisdom.stream_triad_gbps.is_finite() && wisdom.stream_triad_gbps > 0.0 {
        wisdom.stream_triad_gbps
    } else {
        100.0
    };
    let simd_gflops = if wisdom.simd_peak_gflops.is_finite() && wisdom.simd_peak_gflops > 0.0 {
        wisdom.simd_peak_gflops
    } else {
        100.0
    };
    let matrix_gflops = if wisdom.matrix_peak_gflops.is_finite() && wisdom.matrix_peak_gflops > 0.0
    {
        wisdom.matrix_peak_gflops
    } else {
        simd_gflops
    };

    let cpu_compute_gflops = if fp.has_sme2 && matrix_gflops > simd_gflops * 1.1 {
        simd_gflops.max(matrix_gflops * 0.5)
    } else {
        simd_gflops
    };
    let isa_scale = (cpu_compute_gflops / simd_gflops).clamp(1.0, 2.0).sqrt();

    if fp.gpu_is_uma {
        let bytes_term = if wisdom.gpu_crossover_bytes < u64::MAX {
            wisdom.gpu_crossover_bytes as f64
        } else {
            triad_gbps * 1e9 * 20e-6
        };
        let flops_term = if wisdom.gpu_crossover_flops < u64::MAX {
            wisdom.gpu_crossover_flops as f64
        } else {
            cpu_compute_gflops * 1e9 * 25e-6
        };

        let raw_f32 = ((bytes_term / 256.0).max(flops_term / 384.0) * isa_scale)
            .round()
            .clamp(4_096.0, 49_152.0) as usize;
        let f32_min = raw_f32
            .div_ceil(1_024)
            .saturating_mul(1_024)
            .clamp(4_096, 49_152);
        let f64_min = f32_min.saturating_mul(4).clamp(32_768, 262_144);

        (f32_min, f64_min)
    } else {
        let bytes_term = if wisdom.gpu_crossover_bytes < u64::MAX {
            wisdom.gpu_crossover_bytes as f64
        } else {
            triad_gbps * 1e9 * 200e-6
        };
        let flops_term = if wisdom.gpu_crossover_flops < u64::MAX {
            wisdom.gpu_crossover_flops as f64
        } else {
            cpu_compute_gflops * 1e9 * 150e-6
        };

        let raw_f32 = ((bytes_term / 128.0).max(flops_term / 256.0) * isa_scale)
            .round()
            .clamp(65_536.0, 524_288.0) as usize;
        let f32_min = raw_f32
            .div_ceil(4_096)
            .saturating_mul(4_096)
            .clamp(65_536, 524_288);
        let f64_min = f32_min.saturating_mul(2).clamp(131_072, 1_048_576);

        (f32_min, f64_min)
    }
}
