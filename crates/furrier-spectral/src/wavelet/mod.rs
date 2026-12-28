//! Discrete Wavelet Transforms (`DWT`, `IDWT`, multi-level `wavedec`/`waverec`, 2D separable
//! `dwt_2d`/`idwt_2d`, undecimated `MODWT`/`IMODWT`), FFT-based Continuous Wavelet Transform
//! (`CWT`), Synchrosqueezed STFT (`SST`), and Time-Frequency Reassigned Spectrograms.

mod cwt;
mod dwt;
mod filters;
mod modwt;
mod reassign;

pub use cwt::{CwtReport, CwtWavelet, cwt};
pub use dwt::{Dwt1D, Dwt2D, Wavedec1D, dwt_1d, dwt_2d, idwt_1d, idwt_2d, wavedec_1d, waverec_1d};
pub use modwt::{Modwt1D, imodwt_1d, modwt_1d};
pub use reassign::{
    ReassignedReport, SynchrosqueezedReport, reassigned_spectrogram, synchrosqueezed_stft,
};

/// Supported discrete wavelet families for 1D, 2D, multi-level, and MODWT transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WaveletFamily {
    /// Haar wavelet (equivalent to `Daubechies(1)`).
    Haar,
    /// Orthogonal Daubechies family `dbN` with `N` vanishing moments (`1..=20`, filter length `2N`).
    Daubechies(usize),
    /// Least-asymmetric orthogonal Symlet family `symN` (`2..=10`, filter length `2N`).
    Symlet(usize),
    /// Near-symmetric orthogonal Coiflet family `coifN` (`1..=5`, filter length `6N`).
    Coiflet(usize),
    /// Biorthogonal Cohen–Daubechies–Feauveau 9/7 wavelet implemented via Sweldens' 4-step lifting.
    BiorCdf97,
}

/// Signal boundary extension mode for discrete wavelet transforms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryMode {
    /// Symmetric reflection across signal boundaries (default).
    #[default]
    Symmetric,
    /// Periodic circular wrap-around (odd lengths repeat the final sample before decimation).
    Periodic,
    /// Zero-padding outside the finite signal support.
    Zero,
}
