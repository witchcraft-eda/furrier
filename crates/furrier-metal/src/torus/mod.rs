//! Apple Silicon Metal GPU batched Harmonic Balance real quasi-periodic multi-tone torus FFT
//! plans (`MetalTorusPlan<S>` for 1-tone & 2-tone, `MetalTorusPlanNd<S>` for 1–3 tones) in
//! native FP32 (`f32`) and ~48-bit double-single (`f64`).
//!
//! Matches `furrier_spectral::RealTorusPlan` and `RealTorusPlanNd` tone enumeration, box/diamond
//! truncation, Hermitian half-spectrum mapping, and `1 / num_samples` scaling while running
//! scatter/gather and RFFT/IRFFT inside a single `MTLCommandBuffer`.

#![deny(unsafe_op_in_unsafe_fn)]

mod engine;
mod exec;
mod mapping;
mod plan;
mod plan_nd;

pub use mapping::MetalTorusTruncation;
pub use plan::MetalTorusPlan;
pub use plan_nd::MetalTorusPlanNd;
