//! High-speed SerDes eye diagram folding, Clock–Data Recovery (CDR), Dual-Dirac & Q-scale
//! tail-fitted jitter decomposition (`RJ`, `DJ`, `DCD`, `PJ`, `ISI`, `TJ @ BER = 1e-12`),
//! horizontal/vertical bathtub curves, eye mask margins, PAM-4 sign-off (`RLM`, `VEC`, `TDECQ`),
//! and bounded-RAM streaming accumulation (`no_std + alloc`, `#![forbid(unsafe_code)]`).

mod jitter;
mod nrz;
mod pam4;

pub use jitter::{
    BathtubPoint, EyeMask, EyeMaskMargin, JitterDecomposition, ber_from_q_factor, erfc_exact,
    fit_dual_dirac_q_scale, q_factor_from_ber,
};
pub use nrz::{SerdesEyeAccumulator, SerdesEyeOptions, SerdesEyeReport, analyze_serdes_eye};
pub use pam4::{
    Pam4EyeAccumulator, Pam4EyeOptions, Pam4EyeReport, Pam4SubEyeReport, analyze_pam4_eye,
};
