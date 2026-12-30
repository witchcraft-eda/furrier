//! 2D complex-to-complex and real-to-complex FFT plans over row-major slices
//! and [`broomstick_views::MatrixViewMut`].

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx2_transpose;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod avx512_transpose;
mod fft2d;
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub(crate) mod neon_transpose;
mod rfft2d;
#[cfg(test)]
mod tests;
mod transpose;

pub use self::fft2d::FftPlan2D;
pub use self::rfft2d::RfftPlan2D;
pub use self::transpose::{padded_trans_stride, transpose_strided_raw_dispatch, transpose_tiled};
pub(crate) use self::transpose::{
    streaming_store_fence, transpose_complex_strided_from_uninit,
    transpose_complex_strided_from_uninit_streaming, transpose_complex_strided_uninit,
    transpose_complex_strided_uninit_to_uninit, transpose_real_strided_from_uninit,
    transpose_real_strided_uninit, transpose_real_strided_uninit_to_uninit,
};
#[cfg(test)]
pub(crate) use self::transpose::{
    transpose_complex_square_in_place, transpose_real_square_in_place, transpose_square_in_place,
    transpose_strided_uninit,
};
