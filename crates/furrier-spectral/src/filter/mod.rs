//! Digital IIR filter design and zero-allocation second-order-section (SOS) filtering,
//! zero-phase forward-backward filtering ([`SosFilter::filtfilt`]), Parks–McClellan
//! equiripple linear-phase FIR design ([`remez_fir`]), and polyphase rational resampling
//! ([`PolyphaseResampler`], [`resample_poly`]).

mod prototypes;
mod remez;
mod resample;
mod sos;
mod transform;

pub use remez::{RemezBand, remez_fir};
pub use resample::{PolyphaseResampler, resample_poly};
pub use sos::{FilterBand, IirDesign, SosFilter, SosSection};
