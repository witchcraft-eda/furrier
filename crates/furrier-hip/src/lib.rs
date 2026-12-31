#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

//! AMD HIP/ROCm GPU FFT and spectral DSP plans atop Layer-0 [`cauldrun_hip`] (zero `gemmstone*`
//! dependencies and zero build-time `hipcc` / ROCm C++ SDK dependencies).

mod apft;
mod channelizer;
mod conv_nd;
mod convolve;
mod czt;
mod dct;
mod f16;
mod f16_nd;
mod graph;
mod hip_src;
mod kernels;
mod nufft;
mod plan1d;
mod plan2d;
mod plan3d;
mod rfft;
mod scalar;
mod stft;
mod tcfft;
mod torus;
mod welch;
mod workspace;

pub use cauldrun_hip::{
    HIP_BUFFER_ALIGN, HipArena, HipArenaStats, HipBuffer, HipBufferLease, HipComputeGraph,
    HipContext, HipDeviceInfo, HipError, HipEvent, HipFlight, HipFp64Preference, HipGraph,
    HipGraphExec, HipPipelineTelemetry, HipTripleBufferedPipeline, PinnedBufferLease,
    PinnedHostBuffer, c64_to_dsc, ds_to_f64, dsc_to_c64, f64_to_ds, hip_disabled_by_env,
};
pub use cauldrun_scheduler::HardwareWisdom;

pub use apft::HipApftPlan;
pub use channelizer::HipChannelizer;
pub use conv_nd::{HipConvolver2D, HipConvolver3D};
pub use convolve::HipConvolver;
pub use czt::HipCztPlan;
pub use dct::{HipDctPlan, HipDctPlan2D, HipDstPlan, HipDstPlan2D};
pub use f16::HipFftPlanF16;
pub use f16_nd::{HipFftPlan2dF16, HipFftPlan3dF16, HipRfftPlanF16};
pub use graph::{
    HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch, HipTransientAllocation,
    HipTransientBuffer, HipTransientMemoryPlan, PreparedHipGraph,
};
pub use nufft::{
    HipNufftPlan1D, HipNufftPlan2D, HipNufftPlan3D, hip_nufft1d3, hip_nufft1d3_with_precision,
    hip_nufft2d3, hip_nufft2d3_with_precision, hip_nufft3d3, hip_nufft3d3_with_precision,
};
pub use plan1d::HipFftPlan;
pub use plan2d::{HipFftPlan2D, HipRfftPlan2D};
pub use plan3d::{HipFftPlan3D, HipRfftPlan3D};
pub use rfft::HipRfftPlan;
pub use scalar::{
    HipFftPrecision, HipScalar, complex32_to_f16_bits, download_complex_device,
    download_real_device, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits,
    upload_complex_device, upload_f64_coords_and_scratch, upload_real_device,
};
pub use stft::HipStftPlan;
pub use tcfft::{
    HipTcFftPlanBf16, HipTcFftPlanF16, TCFFT_SUPPORTED_LENS, TcFftDispatchGeometry,
    tcfft_dispatch_geometry, tcfft_pack_dft16_bf16, tcfft_pack_dft16_f16, tcfft_pack_twiddles_256,
    tcfft_pack_twiddles_4096,
};
pub use torus::{HipTorusPlan, HipTorusPlanNd};
pub use welch::HipWelchPlan;
pub use workspace::HipWorkspace;

/// Errors produced by `furrier-hip` GPU FFT and spectral DSP plans.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HipFftError {
    /// Underlying HIP runtime, hiprtc compilation, allocation, or dispatch error.
    #[error(transparent)]
    Hip(#[from] HipError),

    /// Core FFT plan or shape error.
    #[error(transparent)]
    Fft(#[from] furrier_core::FftError),

    /// Spectral analysis option or shape error.
    #[error(transparent)]
    Spectral(#[from] furrier_spectral::SpectralError),

    /// Requested transform dimensions exceed 32-bit GPU kernel indexing limits.
    #[error("HIP FFT dimensions exceed u32 GPU index range")]
    ExceedsGpuLimit,
}

/// Load or calibrate a host [`HardwareWisdom`] profile tagged with the active AMD HIP device
/// identity (`info().name`, `info().integrated` as `gpu_is_uma`).
///
/// When `path` is `Some`, checks/persists the atomic JSON calibration cache via
/// [`cauldrun_scheduler::load_or_calibrate_hardware_wisdom_with_gpu`]; when `path` is `None`,
/// uses [`cauldrun_scheduler::default_hardware_wisdom_path`] if available.
#[must_use]
pub fn calibrate_hip_hardware_wisdom(
    scheduler: &cauldrun_scheduler::WorkScheduler,
    path: Option<&std::path::Path>,
) -> HardwareWisdom {
    let (gpu_name, gpu_is_uma) = match HipContext::global() {
        Some(ctx) => (ctx.info().name.as_str(), ctx.info().integrated),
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

/// Derive recommended `(f32_min_elements, f64_min_elements)` AMD HIP GPU offload crossover
/// thresholds empirically from calibrated [`HardwareWisdom`] (`gpu_is_uma`, `stream_triad_gbps`,
/// `simd_peak_gflops`, `matrix_peak_gflops`, `has_avx512`, `gpu_crossover_flops`,
/// `gpu_crossover_bytes`), differentiating discrete PCIe GPUs from integrated UMA APUs.
#[must_use]
pub fn hip_crossover_from_wisdom(wisdom: &HardwareWisdom) -> (usize, usize) {
    let fp = &wisdom.fingerprint;
    let triad_gbps = if wisdom.stream_triad_gbps.is_finite() && wisdom.stream_triad_gbps > 0.0 {
        wisdom.stream_triad_gbps
    } else {
        80.0
    };
    let simd_gflops = if wisdom.simd_peak_gflops.is_finite() && wisdom.simd_peak_gflops > 0.0 {
        wisdom.simd_peak_gflops
    } else {
        150.0
    };
    let matrix_gflops = if wisdom.matrix_peak_gflops.is_finite() && wisdom.matrix_peak_gflops > 0.0
    {
        wisdom.matrix_peak_gflops
    } else {
        simd_gflops
    };

    let cpu_compute_gflops = if fp.has_avx512 {
        simd_gflops.max(matrix_gflops * 0.75)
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
