//! Periodogram, Welch PSD, cross-spectral density (`csd`), magnitude-squared
//! coherence (`coherence`), empirical transfer function (`tfestimate`), reusable
//! [`WelchPlan`], and complex I/Q PSD estimators.

mod estimators;
mod plan;
mod segment;
mod types;

pub use estimators::{
    coherence, csd, periodogram, periodogram_complex, tfestimate, welch, welch_complex,
};
pub use plan::WelchPlan;
pub(crate) use segment::segment_detrend_params;
pub use segment::{
    SegmentPlan, accumulate_segment_power_soa, build_psd_freqs, compute_segment_power,
    knuth_two_sum, neumaier_add_nonneg, segment_power_scratch_req, transform_real_segment,
    transform_real_segment_into,
};
pub use types::{
    CoherenceReport, CsdReport, Detrend, PsdReport, SpectrumScaling, SpectrumSides,
    TransferFunctionReport, WelchOptions, log_band_slope_db_per_decade,
};
