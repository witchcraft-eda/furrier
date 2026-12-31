//! Generic 1D & batched GPU FFT plan (`MetalFftPlan<f32>` for FP32, `MetalFftPlan<f64>` for
//! ~48-bit double-single).

#![deny(unsafe_op_in_unsafe_fn)]

mod exec;
mod factor;
mod icb_cache;
mod params;
mod plan;
mod recorder;

#[cfg(test)]
mod tests;

pub use plan::MetalFftPlan;

pub(crate) use factor::{GpuRadix, factor_high_radix_pow2, high_radix_tg_size, twiddle_f64};
pub(crate) use icb_cache::{OwnedIcbKey, PlanIcbCache};
pub(crate) use params::{
    ParamBox, PassBufferBinding, SUB_BUFFER_ALIGN, checked_align_up, norm_tag, to_u32,
};
pub(crate) use recorder::{PassRecorder, PreparedPasses, encode_transpose, queue_kind_to_priority};
