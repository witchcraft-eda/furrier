//! Apple Silicon Metal GPU 1D, 2D, and 3D Non-Uniform Fast Fourier Transforms (Types 1, 2, and 3)
//! for FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Uses Barnett et al. (2019) Exponential-of-Semicircle (ES) kernels with 48-node Gauss–Legendre
//! Fourier deconvolution and race-free bin-sorted voxel-centric gathering (zero GPU atomics,
//! 100% deterministic in both FP32 and ~48-bit double-single). Spreading/interpolation, fine-grid
//! GPU FFT, and deconvolution run inside a single `MTLCommandBuffer`.

#![deny(unsafe_op_in_unsafe_fn)]

mod common;
mod plan1d;
mod plan2d;
mod plan3d;
mod type3;

pub use plan1d::MetalNufftPlan1D;
pub use plan2d::MetalNufftPlan2D;
pub use plan3d::MetalNufftPlan3D;
pub use type3::{
    metal_nufft1d3, metal_nufft1d3_with_options, metal_nufft2d3, metal_nufft2d3_with_options,
    metal_nufft3d3, metal_nufft3d3_with_options,
};
