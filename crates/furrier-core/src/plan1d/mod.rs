//! 1D complex-to-complex FFT plans (mixed-radix Stockham `(16, 8, 4, 2, 3, 5, 7)`,
//! Cooley–Tukey composite factorization, Rader small primes, and 7-smooth Bluestein).

use alloc::boxed::Box;
use alloc::vec::Vec;

use broomstick_complex::Complex;
use broomstick_core::Float;

mod cache;
mod exec;
mod factor;
mod plan;
mod runners;
#[cfg(test)]
mod tests;

pub(crate) use self::cache::check_stack;
#[cfg(test)]
pub(crate) use self::cache::detected_l3_bytes;
pub use self::cache::dif_padded_stride;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Radix {
    R2,
    R3,
    R4,
    R5,
    R7,
    R8,
    R16,
}

impl Radix {
    #[inline]
    pub(super) const fn factor(self) -> usize {
        match self {
            Self::R2 => 2,
            Self::R3 => 3,
            Self::R4 => 4,
            Self::R5 => 5,
            Self::R7 => 7,
            Self::R8 => 8,
            Self::R16 => 16,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct StockhamStage<F> {
    pub(super) radix: Radix,
    pub(super) m: usize,
    pub(super) q: usize,
    pub(super) twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
pub(super) struct BluesteinData<F: Float> {
    pub(super) fft_len: usize,
    pub(super) chirp: Vec<Complex<F>>,
    pub(super) kernel_fft_scaled: Vec<Complex<F>>,
    pub(super) inner: Box<FftPlan<F>>,
}

#[derive(Clone, Debug)]
pub(super) struct RaderData<F: Float> {
    pub(super) in_perm: Vec<usize>,
    pub(super) out_perm: Vec<usize>,
    pub(super) kernel_fwd: Vec<Complex<F>>,
    pub(super) kernel_inv: Vec<Complex<F>>,
    pub(super) inner: Box<FftPlan<F>>,
}

#[derive(Clone, Debug)]
pub(super) struct DifSplitData<F: Float> {
    pub(super) radix: usize,
    pub(super) m: usize,
    pub(super) sub: Box<FftPlan<F>>,
    pub(super) twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
pub(super) struct FourStepData<F: Float> {
    pub(super) n1: usize,
    pub(super) n2: usize,
    pub(super) plan1: Box<FftPlan<F>>,
    pub(super) plan2: Box<FftPlan<F>>,
    pub(super) twiddles: Vec<Complex<F>>,
}

#[derive(Clone, Debug)]
pub(super) struct VerticalFourStepData<F: Float> {
    pub(super) n1: usize,
    pub(super) n2: usize,
    pub(super) tw1: Vec<Complex<F>>,
    pub(super) tw2: Vec<Complex<F>>,
    /// Single contiguous allocation storing `[re_0..len, pad..., im_0..len]` to avoid
    /// 4 KiB L1d set-aliasing between `re` and `im` twiddle planes.
    pub(super) tw_inter_soa: Vec<F>,
    pub(super) tw_inter_im_off: usize,
}

#[derive(Clone, Debug)]
pub(super) enum PlanKind<F: Float> {
    Trivial,
    Fixed2,
    Fixed3,
    Fixed4,
    Fixed5,
    Fixed7,
    Fixed8,
    Fixed16,
    Fixed32 { twiddles: Box<[Complex<F>; 24]> },
    Fixed64 { twiddles: Box<[Complex<F>; 56]> },
    Fixed128 { twiddles: Box<[Complex<F>; 112]> },
    GeneratedCodelet,
    VerticalFourStep(VerticalFourStepData<F>),
    Stockham(Vec<StockhamStage<F>>),
    DifSplit(DifSplitData<F>),
    FourStep(FourStepData<F>),
    Rader(RaderData<F>),
    Bluestein(BluesteinData<F>),
}

/// Internal borrowed view of a DIF radix-4/radix-8 split decomposition for `furrier-parallel`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct DifSplitView<'a, F: Float> {
    /// Split radix (`4` or `8`).
    pub radix: usize,
    /// Sub-transform length (`N / radix`).
    pub m: usize,
    /// Length-`m` sub-plan.
    pub sub: &'a FftPlan<F>,
    /// Forward DIF split twiddles (`(radix - 1) * m`).
    pub twiddles: &'a [Complex<F>],
}

/// Internal borrowed view of a four-step decomposition for `furrier-parallel`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct FourStepView<'a, F: Float> {
    /// Column length (first transform).
    pub n1: usize,
    /// Row length (second transform).
    pub n2: usize,
    /// Length-`n1` sub-plan.
    pub plan1: &'a FftPlan<F>,
    /// Length-`n2` sub-plan.
    pub plan2: &'a FftPlan<F>,
    /// Forward inter-factor twiddles (`n2 * n1`, row-major in `(i2, k1)`).
    pub twiddles: &'a [Complex<F>],
}

/// Internal borrowed view of a Bluestein decomposition for `furrier-parallel`.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct BluesteinView<'a, F: Float> {
    /// Zero-padded convolution FFT length (`>= 2*N - 1`, 7-smooth).
    pub fft_len: usize,
    /// Chirp weights of length `N`.
    pub chirp: &'a [Complex<F>],
    /// Pre-scaled FFT of the Bluestein convolution kernel of length `fft_len`.
    pub kernel_fft_scaled: &'a [Complex<F>],
    /// Inner 7-smooth FFT plan of length `fft_len`.
    pub inner: &'a FftPlan<F>,
}

/// Precomputed 1D complex-to-complex FFT plan for any length `N >= 1`.
///
/// Transforms are **unnormalized** in both directions:
/// - Forward: `X[k] = sum_{n=0}^{N-1} x[n] * exp(-i * 2*pi * k * n / N)`
/// - Inverse: `x[n] = sum_{k=0}^{N-1} X[k] * exp(+i * 2*pi * k * n / N)`
///
/// Use [`Self::inverse_normalized_with_stack`] or [`Self::inverse_normalized_in_place`]
/// to scale the inverse by `1 / N`.
///
/// Execution strategy:
/// - Small fixed lengths (`1, 2, 3, 4, 5, 7, 8, 16, 32, 64, 128`): zero-scratch in-place codelets.
/// - 7-smooth lengths (`2^a * 3^b * 5^c * 7^d`): auto-sorting Stockham mixed-radix `(8, 4, 2, 3, 5, 7)`.
/// - General composite lengths: four-step Cooley–Tukey split isolating smooth and prime factors.
/// - Small primes `p <= 257` with 7-smooth `p - 1`: zero-padding Rader cyclic convolution.
/// - Remaining large primes: Bluestein's algorithm over the smallest 7-smooth length `>= 2*N - 1`.
#[derive(Clone, Debug)]
pub struct FftPlan<F: Float> {
    pub(super) len: usize,
    pub(super) kind: PlanKind<F>,
}
