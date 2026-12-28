//! Real-to-real Discrete Cosine Transforms (DCT I–IV) and Discrete Sine Transforms (DST I–IV)
//! in `O(N log N)` via [`crate::FftPlan`] and [`crate::RfftPlan`].
//!
//! All unnormalized and orthonormal definitions match `scipy.fft.dct` / `scipy.fft.dst`
//! and FFTW3 (`REDFT00`/`10`/`01`/`11`, `RODFT00`/`10`/`01`/`11`).

mod dct1d;
mod dst1d;
mod plan2d;
mod plan_nd;

pub use dct1d::DctPlan;
pub use dst1d::DstPlan;
pub use plan_nd::{DctPlanNd, DstPlanNd};
pub use plan2d::{DctPlan2D, DstPlan2D};

/// Normalization mode for Discrete Cosine and Sine Transforms (`DctPlan` / `DstPlan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DctNorm {
    /// Standard unnormalized FFTW3 / `scipy.fft.{dct,dst}(..., norm=None)` scaling.
    #[default]
    Unnormalized,

    /// Orthonormal / unitary scaling (`Q^T Q = I`), matching `scipy.fft.{dct,dst}(..., norm="ortho")`.
    Ortho,
}

/// Variant of the Discrete Cosine Transform (Types I–IV).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DctType {
    /// DCT-I (`REDFT00`, Chebyshev nodes, requires `N >= 2`). Self-inverse when orthonormal.
    Type1,

    /// DCT-II (`REDFT10`, the standard DCT). Inverse is [`DctType::Type3`].
    Type2,

    /// DCT-III (`REDFT01`, inverse of DCT-II).
    Type3,

    /// DCT-IV (`REDFT11`, MDCT/filterbank building block). Self-inverse when orthonormal.
    Type4,
}

/// Variant of the Discrete Sine Transform (Types I–IV).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DstType {
    /// DST-I (`RODFT00`, Dirichlet boundary Poisson solver). Self-inverse when orthonormal.
    Type1,

    /// DST-II (`RODFT10`). Inverse is [`DstType::Type3`].
    Type2,

    /// DST-III (`RODFT01`, inverse of DST-II).
    Type3,

    /// DST-IV (`RODFT11`). Self-inverse when orthonormal.
    Type4,
}
