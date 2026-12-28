//! Higher-Order Spectra (`Bispectrum`/`Bicoherence`, `Trispectrum`/`Tricoherence`) and
//! nonlinear RF Power Amplifier (`PA`) behavioral modeling (`GMP`, `Volterra`, and Indirect
//! Learning Architecture `DPD`) in `#![no_std]` + `alloc` with `#![forbid(unsafe_code)]`.
//!
//! - [`bispectrum`] / [`bispectrum_ensemble`]: Direct segment-averaged bispectrum and Kim–Powers
//!   normalized squared bicoherence $b^2(f_1, f_2) \in [0, 1]$ for isolating quadratic
//!   phase-coupled tones from uncoupled broadband noise or independent spurs.
//! - [`trispectrum_query`] / [`trispectrum_query_ensemble`] / [`trispectrum_slice`]: Fourth-order
//!   cumulant/moment spectra and normalized tricoherence $t^2(f_1, f_2, f_3) \in [0, 1]$,
//!   supporting signed bin queries for both sum-frequency ($f_1 + f_2 + f_3$) and RF cubic
//!   intermodulation ($2 f_1 - f_2$ `IMD3`) phase coupling.
//! - [`GmpModel`] / [`extract_dpd_ila`]: Morgan Generalized Memory Polynomial (`GMP`) complex
//!   baseband PA behavioral modeling via column-scaled complex Householder QR least squares,
//!   zero-allocation [`GmpModel::apply_into`], and Indirect Learning Architecture (`ILA`) Digital
//!   Pre-Distortion (`DPD`) extraction.
//! - [`VolterraModel`]: Truncated 1st + 3rd-order symmetric baseband Volterra series behavioral
//!   extractor and evaluator.

mod gmp;
mod hos;
mod linalg;
mod volterra;

pub use gmp::{DpdReport, GmpConfig, GmpFitReport, GmpModel, GmpTerm, extract_dpd_ila};
pub use hos::{
    BispectrumReport, HigherOrderOptions, TrispectrumPoint, TrispectrumQuery,
    TrispectrumSliceReport, bispectrum, bispectrum_ensemble, trispectrum_query,
    trispectrum_query_ensemble, trispectrum_slice,
};
pub use linalg::nmse_db;
pub(crate) use linalg::solve_complex_ls_qr;
pub use volterra::{VolterraConfig, VolterraFitReport, VolterraModel, VolterraTerm};
