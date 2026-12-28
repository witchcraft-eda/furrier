use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::size_of;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::StackReq;

use crate::FftError;
use crate::kernels;
use crate::plan2d::padded_trans_stride;
use crate::planner::next_fast_len;
use crate::twiddle::{bluestein_chirp, twiddle};
use crate::wisdom::{FftWisdom, PlanStrategy};
#[cfg(feature = "std")]
use crate::wisdom::{PlanEffort, WisdomEntry, WisdomPrecision};

use super::cache::{
    dif_padded_stride, four_step_aos_panel_width, four_step_smooth_threshold,
    valid_vertical_four_step_factors, vertical_four_step_factors, vertical_s_stride,
};
#[cfg(feature = "std")]
use super::factor::{
    benchmark_plan_aos, benchmark_plan_soa, factor_7_smooth_r4, factor_7_smooth_r16,
};
use super::factor::{
    build_fixed_32_twiddles, build_fixed_64_twiddles, build_fixed_128_twiddles, build_four_step,
    build_rader, build_stockham_stages, build_vertical_four_step, factor_7_smooth, is_prime,
    split_composite, split_four_step_smooth, split_plane_len, try_build_dif_split,
};
use super::{
    BluesteinData, BluesteinView, DifSplitData, DifSplitView, FftPlan, FourStepView, PlanKind,
    Radix, StockhamStage,
};

impl<F: Float> FftPlan<F> {
    /// Construct a reusable 1D FFT plan for length `len >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`.
    pub fn new(len: usize) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        let fixed_kind = match len {
            1 => Some(PlanKind::Trivial),
            2 => Some(PlanKind::Fixed2),
            3 => Some(PlanKind::Fixed3),
            4 => Some(PlanKind::Fixed4),
            5 => Some(PlanKind::Fixed5),
            7 => Some(PlanKind::Fixed7),
            8 => Some(PlanKind::Fixed8),
            16 => Some(PlanKind::Fixed16),
            32 => Some(PlanKind::Fixed32 {
                twiddles: build_fixed_32_twiddles(),
            }),
            64 => Some(PlanKind::Fixed64 {
                twiddles: build_fixed_64_twiddles(),
            }),
            128 => Some(PlanKind::Fixed128 {
                twiddles: build_fixed_128_twiddles(),
            }),
            _ => None,
        };

        if let Some(kind) = fixed_kind {
            return Ok(Self { len, kind });
        }

        if kernels::generated::supports_generated_codelet(len) {
            return Ok(Self {
                len,
                kind: PlanKind::GeneratedCodelet,
            });
        }

        if let Some((n1, n2)) = vertical_four_step_factors::<F>(len) {
            return Ok(Self {
                len,
                kind: PlanKind::VerticalFourStep(build_vertical_four_step(n1, n2)),
            });
        }

        if len >= four_step_smooth_threshold::<F>()
            && let Some((n1, n2)) = split_four_step_smooth(len)
        {
            return Ok(Self {
                len,
                kind: PlanKind::FourStep(build_four_step(n1, n2)?),
            });
        }

        if let Some(radices) = factor_7_smooth(len) {
            if let Some(split) = try_build_dif_split(len)? {
                return Ok(Self {
                    len,
                    kind: PlanKind::DifSplit(split),
                });
            }

            let stages = build_stockham_stages(len, &radices);
            return Ok(Self {
                len,
                kind: PlanKind::Stockham(stages),
            });
        }

        // General composite lengths: split into smooth and/or prime factors via 4-step Cooley–Tukey
        // instead of falling back to full-length Bluestein.
        if let Some((n1, n2)) = split_composite(len) {
            return Ok(Self {
                len,
                kind: PlanKind::FourStep(build_four_step(n1, n2)?),
            });
        }

        // Small primes where `p - 1` is 7-smooth execute via Rader's algorithm without zero padding.
        if (11..=257).contains(&len) && is_prime(len) && factor_7_smooth(len - 1).is_some() {
            let rader = build_rader(len)?;
            return Ok(Self {
                len,
                kind: PlanKind::Rader(rader),
            });
        }

        // General prime length: Bluestein's algorithm over the smallest 7-smooth length >= 2*len - 1.
        // Precompute the convolution kernel in `f64` at plan time for maximal `f32` and `f64` accuracy.
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow);
        }

        let inner = Self::new(fft_len)?;
        let chirp_f64: Vec<Complex<f64>> =
            (0..len).map(|n| bluestein_chirp::<f64>(n, len)).collect();
        let chirp: Vec<Complex<F>> = chirp_f64
            .iter()
            .map(|z| Complex::new(F::from_f64(z.re), F::from_f64(z.im)))
            .collect();

        let inner_f64 = FftPlan::<f64>::new(fft_len)?;
        let mut kernel_f64 = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];
        kernel_f64[0] = Complex::new(1.0, 0.0);

        for m in 1..len {
            let c = chirp_f64[m].conj();
            kernel_f64[m] = c;
            kernel_f64[fft_len - m] = c;
        }

        inner_f64.forward_in_place(&mut kernel_f64)?;
        let inv_m = 1.0 / (fft_len as f64);
        let kernel: Vec<Complex<F>> = kernel_f64
            .into_iter()
            .map(|slot| Complex::new(F::from_f64(slot.re * inv_m), F::from_f64(slot.im * inv_m)))
            .collect();

        Ok(Self {
            len,
            kind: PlanKind::Bluestein(BluesteinData {
                fft_len,
                chirp,
                kernel_fft_scaled: kernel,
                inner: Box::new(inner),
            }),
        })
    }

    /// Construct a 1D FFT plan for length `len` using a pre-recorded [`FftWisdom`] table.
    ///
    /// If `wisdom` contains a valid strategy for `(F, len)`, that strategy is instantiated
    /// directly with zero benchmarking overhead; otherwise falls back to [`Self::new`].
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal dimensions overflow `usize`.
    pub fn with_wisdom(len: usize, wisdom: &FftWisdom) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if let Some(entry) = wisdom.get::<F>(len)
            && let Ok(plan) = Self::from_strategy(len, &entry.strategy)
        {
            return Ok(plan);
        }

        Self::new(len)
    }

    /// Construct a 1D FFT plan for length `len` at the requested [`PlanEffort`], consulting
    /// and updating `wisdom`.
    ///
    /// - If `wisdom` already holds a valid entry for `(F, len)`, it is reused immediately
    ///   without re-benchmarking.
    /// - Under [`PlanEffort::Estimate`], selects the built-in heuristic strategy and records it.
    /// - Under [`PlanEffort::Measure`] or [`PlanEffort::Patient`], empirically benchmarks all
    ///   candidate decompositions on the host CPU, records the fastest strategy and AoS/SoA
    ///   preference into `wisdom`, and returns the winning plan.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::ZeroLength`] when `len == 0`, or [`FftError::SizeOverflow`] if
    /// internal dimensions overflow `usize`.
    #[cfg(feature = "std")]
    pub fn new_with_effort(
        len: usize,
        effort: PlanEffort,
        wisdom: &mut FftWisdom,
    ) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        if let Some(entry) = wisdom.get::<F>(len)
            && let Ok(plan) = Self::from_strategy(len, &entry.strategy)
        {
            return Ok(plan);
        }

        if effort == PlanEffort::Estimate {
            let plan = Self::new(len)?;
            wisdom.insert(WisdomEntry {
                len,
                precision: WisdomPrecision::of::<F>(),
                strategy: plan.current_strategy(),
                prefer_split: false,
                measured_ns: 0,
            });
            return Ok(plan);
        }

        let candidates = Self::candidate_strategies(len, effort);
        let target_ns: u128 = match effort {
            PlanEffort::Estimate => 0,
            PlanEffort::Measure => 120_000,
            PlanEffort::Patient => 300_000,
        };

        let mut best_plan: Option<Self> = None;
        let mut best_strategy: Option<PlanStrategy> = None;
        let mut best_ns = u64::MAX;

        for strategy in candidates {
            let Ok(cand) = Self::from_strategy(len, &strategy) else {
                continue;
            };

            let ns = benchmark_plan_aos(&cand, target_ns);
            if ns < best_ns || best_plan.is_none() {
                best_ns = ns;
                best_plan = Some(cand);
                best_strategy = Some(strategy);
            }
        }

        let winner = match best_plan {
            Some(p) => p,
            None => Self::new(len)?,
        };
        let strategy = best_strategy.unwrap_or_else(|| winner.current_strategy());
        let split_ns = benchmark_plan_soa(&winner, target_ns);
        let prefer_split = split_ns < best_ns;
        let measured_ns = best_ns.min(split_ns);

        wisdom.insert(WisdomEntry {
            len,
            precision: WisdomPrecision::of::<F>(),
            strategy,
            prefer_split,
            measured_ns,
        });

        Ok(winner)
    }

    /// Return the [`PlanStrategy`] descriptor corresponding to this plan's active backend.
    #[must_use]
    pub fn strategy(&self) -> PlanStrategy {
        self.current_strategy()
    }

    fn current_strategy(&self) -> PlanStrategy {
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::Fixed32 { .. }
            | PlanKind::Fixed64 { .. }
            | PlanKind::Fixed128 { .. } => PlanStrategy::FixedCodelet,
            PlanKind::GeneratedCodelet => PlanStrategy::GeneratedCodelet,
            PlanKind::VerticalFourStep(v) => PlanStrategy::VerticalFourStep { n1: v.n1, n2: v.n2 },
            PlanKind::Stockham(stages) => PlanStrategy::Stockham {
                radices: stages.iter().map(|s| s.radix.factor() as u8).collect(),
            },
            PlanKind::DifSplit(d) => PlanStrategy::DifSplit { radix: d.radix },
            PlanKind::FourStep(fs) => PlanStrategy::FourStep {
                n1: fs.n1,
                n2: fs.n2,
            },
            PlanKind::Rader(_) => PlanStrategy::Rader,
            PlanKind::Bluestein(_) => PlanStrategy::Bluestein,
        }
    }

    fn from_strategy(len: usize, strategy: &PlanStrategy) -> Result<Self, FftError> {
        if len == 0 {
            return Err(FftError::ZeroLength);
        }

        match strategy {
            PlanStrategy::FixedCodelet => {
                let fixed_kind = match len {
                    1 => PlanKind::Trivial,
                    2 => PlanKind::Fixed2,
                    3 => PlanKind::Fixed3,
                    4 => PlanKind::Fixed4,
                    5 => PlanKind::Fixed5,
                    7 => PlanKind::Fixed7,
                    8 => PlanKind::Fixed8,
                    16 => PlanKind::Fixed16,
                    32 => PlanKind::Fixed32 {
                        twiddles: build_fixed_32_twiddles(),
                    },
                    64 => PlanKind::Fixed64 {
                        twiddles: build_fixed_64_twiddles(),
                    },
                    128 => PlanKind::Fixed128 {
                        twiddles: build_fixed_128_twiddles(),
                    },
                    _ => {
                        return Err(FftError::InvalidParameter {
                            message: alloc::format!("no fixed codelet for length {len}"),
                        });
                    }
                };
                Ok(Self {
                    len,
                    kind: fixed_kind,
                })
            }

            PlanStrategy::GeneratedCodelet => {
                if kernels::generated::supports_generated_codelet(len) {
                    Ok(Self {
                        len,
                        kind: PlanKind::GeneratedCodelet,
                    })
                } else {
                    Err(FftError::InvalidParameter {
                        message: alloc::format!("no generated codelet for length {len}"),
                    })
                }
            }

            PlanStrategy::VerticalFourStep { n1, n2 } => {
                let valid = valid_vertical_four_step_factors::<F>(len) == Some((*n1, *n2));
                if !valid {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!(
                            "invalid vertical four-step factors ({n1}, {n2}) for length {len}"
                        ),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::VerticalFourStep(build_vertical_four_step(*n1, *n2)),
                })
            }

            PlanStrategy::Stockham { radices } => {
                if radices.is_empty() {
                    return Err(FftError::InvalidParameter {
                        message: "Stockham radix list must be non-empty".into(),
                    });
                }

                let mut parsed = Vec::with_capacity(radices.len());
                let mut prod = 1usize;

                for &r in radices {
                    let rad = match r {
                        2 => Radix::R2,
                        3 => Radix::R3,
                        4 => Radix::R4,
                        5 => Radix::R5,
                        7 => Radix::R7,
                        8 => Radix::R8,
                        16 => Radix::R16,
                        _ => {
                            return Err(FftError::InvalidParameter {
                                message: alloc::format!("unsupported Stockham radix {r}"),
                            });
                        }
                    };
                    prod = prod
                        .checked_mul(rad.factor())
                        .ok_or(FftError::SizeOverflow)?;
                    parsed.push(rad);
                }

                if prod != len {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!(
                            "Stockham radix product {prod} does not match length {len}"
                        ),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::Stockham(build_stockham_stages(len, &parsed)),
                })
            }

            PlanStrategy::DifSplit { radix } => {
                if (*radix != 4 && *radix != 8) || !len.is_multiple_of(*radix) || len / *radix < 16
                {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!("invalid DIF split radix {radix} for length {len}"),
                    });
                }

                let m = len / *radix;
                let sub = Box::new(Self::new(m)?);
                let mut twiddles = Vec::with_capacity((*radix - 1) * m);

                for p in 1..*radix {
                    for j in 0..m {
                        twiddles.push(twiddle(p * j, len, false));
                    }
                }

                Ok(Self {
                    len,
                    kind: PlanKind::DifSplit(DifSplitData {
                        radix: *radix,
                        m,
                        sub,
                        twiddles,
                    }),
                })
            }

            PlanStrategy::FourStep { n1, n2 } => {
                if *n1 < 2 || *n2 < 2 || n1.checked_mul(*n2) != Some(len) {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!(
                            "invalid 4-step factors ({n1}, {n2}) for length {len}"
                        ),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::FourStep(build_four_step(*n1, *n2)?),
                })
            }

            PlanStrategy::Rader => {
                if len < 3 || !is_prime(len) || factor_7_smooth(len - 1).is_none() {
                    return Err(FftError::InvalidParameter {
                        message: alloc::format!("Rader algorithm not applicable to length {len}"),
                    });
                }

                Ok(Self {
                    len,
                    kind: PlanKind::Rader(build_rader(len)?),
                })
            }

            PlanStrategy::Bluestein => Self::build_bluestein_plan(len),
        }
    }

    fn build_bluestein_plan(len: usize) -> Result<Self, FftError> {
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow);
        }

        let inner = Self::new(fft_len)?;
        let chirp_f64: Vec<Complex<f64>> =
            (0..len).map(|n| bluestein_chirp::<f64>(n, len)).collect();
        let chirp: Vec<Complex<F>> = chirp_f64
            .iter()
            .map(|z| Complex::new(F::from_f64(z.re), F::from_f64(z.im)))
            .collect();

        let inner_f64 = FftPlan::<f64>::new(fft_len)?;
        let mut kernel_f64 = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];
        kernel_f64[0] = Complex::new(1.0, 0.0);

        for m in 1..len {
            let c = chirp_f64[m].conj();
            kernel_f64[m] = c;
            kernel_f64[fft_len - m] = c;
        }

        inner_f64.forward_in_place(&mut kernel_f64)?;
        let inv_m = 1.0 / (fft_len as f64);
        let kernel: Vec<Complex<F>> = kernel_f64
            .into_iter()
            .map(|slot| Complex::new(F::from_f64(slot.re * inv_m), F::from_f64(slot.im * inv_m)))
            .collect();

        Ok(Self {
            len,
            kind: PlanKind::Bluestein(BluesteinData {
                fft_len,
                chirp,
                kernel_fft_scaled: kernel,
                inner: Box::new(inner),
            }),
        })
    }

    #[cfg(feature = "std")]
    fn candidate_strategies(len: usize, effort: PlanEffort) -> Vec<PlanStrategy> {
        let mut out = Vec::new();
        let push_unique = |list: &mut Vec<PlanStrategy>, strat: PlanStrategy| {
            if !list.contains(&strat) {
                list.push(strat);
            }
        };

        if matches!(len, 1 | 2 | 3 | 4 | 5 | 7 | 8 | 16 | 32 | 64 | 128) {
            push_unique(&mut out, PlanStrategy::FixedCodelet);
        }

        if kernels::generated::supports_generated_codelet(len) {
            push_unique(&mut out, PlanStrategy::GeneratedCodelet);
        }

        if let Some((n1, n2)) = vertical_four_step_factors::<F>(len) {
            push_unique(&mut out, PlanStrategy::VerticalFourStep { n1, n2 });
        }

        if let Some(default_rad) = factor_7_smooth(len) {
            let default_u8: Vec<u8> = default_rad.iter().map(|r| r.factor() as u8).collect();
            push_unique(
                &mut out,
                PlanStrategy::Stockham {
                    radices: default_u8,
                },
            );

            // Alternative radix-4-biased and radix-16-biased Stockham orderings for powers of 2
            if let Some(alt_r4) = factor_7_smooth_r4(len) {
                push_unique(&mut out, PlanStrategy::Stockham { radices: alt_r4 });
            }

            if effort == PlanEffort::Patient
                && let Some(alt_r16) = factor_7_smooth_r16(len)
            {
                push_unique(&mut out, PlanStrategy::Stockham { radices: alt_r16 });
            }

            if len >= 2048 {
                if len.is_multiple_of(4) && len / 4 >= 16 {
                    push_unique(&mut out, PlanStrategy::DifSplit { radix: 4 });
                }
                if len.is_multiple_of(8) && len / 8 >= 16 {
                    push_unique(&mut out, PlanStrategy::DifSplit { radix: 8 });
                }
            }

            if len >= 1024
                && let Some((n1, n2)) = split_four_step_smooth(len)
            {
                push_unique(&mut out, PlanStrategy::FourStep { n1, n2 });

                if effort == PlanEffort::Patient {
                    if n1 != n2 {
                        push_unique(&mut out, PlanStrategy::FourStep { n1: n2, n2: n1 });
                    }
                    if n1.is_multiple_of(2) && n1 / 2 >= 16 {
                        push_unique(
                            &mut out,
                            PlanStrategy::FourStep {
                                n1: n1 / 2,
                                n2: n2 * 2,
                            },
                        );
                    }
                    if n2.is_multiple_of(2) && n2 / 2 >= 16 {
                        push_unique(
                            &mut out,
                            PlanStrategy::FourStep {
                                n1: n1 * 2,
                                n2: n2 / 2,
                            },
                        );
                    }
                }
            }
        } else if let Some((n1, n2)) = split_composite(len) {
            push_unique(&mut out, PlanStrategy::FourStep { n1, n2 });

            if effort == PlanEffort::Patient && n1 != n2 {
                push_unique(&mut out, PlanStrategy::FourStep { n1: n2, n2: n1 });
            }
        } else {
            if (11..=257).contains(&len) && is_prime(len) && factor_7_smooth(len - 1).is_some() {
                push_unique(&mut out, PlanStrategy::Rader);
            }
            if len >= 2 {
                push_unique(&mut out, PlanStrategy::Bluestein);
            }
        }

        out
    }

    /// Transform length `N`.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false` since valid plans have `len >= 1`.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Internal decomposition accessor for `furrier-parallel`'s multi-threaded 4-step 1D FFT.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn four_step_view(&self) -> Option<FourStepView<'_, F>> {
        match &self.kind {
            PlanKind::FourStep(fs) => Some(FourStepView {
                n1: fs.n1,
                n2: fs.n2,
                plan1: &fs.plan1,
                plan2: &fs.plan2,
                twiddles: &fs.twiddles,
            }),
            _ => None,
        }
    }

    /// Internal decomposition accessor for `furrier-parallel`'s multi-threaded DIF-split 1D FFT.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn dif_split_view(&self) -> Option<DifSplitView<'_, F>> {
        match &self.kind {
            PlanKind::DifSplit(d) => Some(DifSplitView {
                radix: d.radix,
                m: d.m,
                sub: &d.sub,
                twiddles: &d.twiddles,
            }),
            _ => None,
        }
    }

    /// Internal decomposition accessor for `furrier-parallel`'s multi-threaded Bluestein 1D FFT.
    #[doc(hidden)]
    #[must_use]
    #[inline]
    pub fn bluestein_view(&self) -> Option<BluesteinView<'_, F>> {
        match &self.kind {
            PlanKind::Bluestein(b) => Some(BluesteinView {
                fft_len: b.fft_len,
                chirp: &b.chirp,
                kernel_fft_scaled: &b.kernel_fft_scaled,
                inner: &b.inner,
            }),
            _ => None,
        }
    }

    /// Estimated heap memory footprint of this plan in bytes (used for byte-budgeted caching).
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let own = size_of::<Self>();
        let elem = size_of::<Complex<F>>();

        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::GeneratedCodelet => own,
            PlanKind::Fixed32 { .. } => own + 24 * elem,
            PlanKind::Fixed64 { .. } => own + 56 * elem,
            PlanKind::Fixed128 { .. } => own + 112 * elem,
            PlanKind::VerticalFourStep(v) => {
                own + (v.tw1.len() + v.tw2.len()) * elem + v.tw_inter_soa.len() * size_of::<F>()
            }
            PlanKind::Stockham(stages) => {
                own + stages
                    .iter()
                    .map(|s| size_of::<StockhamStage<F>>() + s.twiddles.len() * elem)
                    .sum::<usize>()
            }
            PlanKind::DifSplit(d) => own + d.twiddles.len() * elem + d.sub.estimated_bytes(),
            PlanKind::FourStep(fs) => {
                own + fs.twiddles.len() * elem
                    + fs.plan1.estimated_bytes()
                    + fs.plan2.estimated_bytes()
            }
            PlanKind::Rader(r) => {
                own + (r.in_perm.len() + r.out_perm.len()) * size_of::<usize>()
                    + (r.kernel_fwd.len() + r.kernel_inv.len()) * elem
                    + r.inner.estimated_bytes()
            }
            PlanKind::Bluestein(b) => {
                own + (b.chirp.len() + b.kernel_fft_scaled.len()) * elem + b.inner.estimated_bytes()
            }
        }
    }

    /// Scratch memory requirement for zero-allocation execution on a [`dyn_stack::MemStack`].
    #[must_use]
    #[inline]
    pub fn scratch_req(&self) -> StackReq {
        match &self.kind {
            PlanKind::Trivial
            | PlanKind::Fixed2
            | PlanKind::Fixed3
            | PlanKind::Fixed4
            | PlanKind::Fixed5
            | PlanKind::Fixed7
            | PlanKind::Fixed8
            | PlanKind::Fixed16
            | PlanKind::Fixed32 { .. }
            | PlanKind::Fixed64 { .. }
            | PlanKind::Fixed128 { .. }
            | PlanKind::GeneratedCodelet => StackReq::EMPTY,
            PlanKind::VerticalFourStep(v) => {
                let s_stride = vertical_s_stride::<F>(v.n2);
                let elems = v.n1 * s_stride;
                let plane = split_plane_len(elems);
                StackReq::new::<F>(plane).and(StackReq::new::<F>(elems))
            }
            PlanKind::Stockham(_) => StackReq::new::<Complex<F>>(self.len),
            PlanKind::DifSplit(d) => {
                let stride = dif_padded_stride(d.m);
                StackReq::new::<Complex<F>>(d.radix * stride).and(d.sub.scratch_req())
            }
            PlanKind::FourStep(fs) => {
                let mid_elems = fs.n1 * padded_trans_stride(fs.n2);
                let panel_elems =
                    four_step_aos_panel_width::<F>(fs.n1, fs.n2) * padded_trans_stride(fs.n1);
                StackReq::new::<Complex<F>>(mid_elems)
                    .and(StackReq::new::<Complex<F>>(panel_elems))
                    .and(StackReq::any_of(&[
                        fs.plan1.scratch_req(),
                        fs.plan2.scratch_req(),
                    ]))
            }
            PlanKind::Rader(r) => {
                StackReq::new::<Complex<F>>(self.len - 1).and(r.inner.scratch_req())
            }
            PlanKind::Bluestein(b) => {
                StackReq::new::<Complex<F>>(b.fft_len).and(b.inner.scratch_req())
            }
        }
    }

    /// Internal twiddle accessor for direct vertical 32-point 2D column FFTs.
    #[inline]
    pub(crate) fn fixed_32_twiddles(&self) -> Option<&[Complex<F>; 24]> {
        match &self.kind {
            PlanKind::Fixed32 { twiddles } => Some(twiddles),
            _ => None,
        }
    }

    /// Internal twiddle accessor for direct vertical 64-point 2D column FFTs.
    #[inline]
    pub(crate) fn fixed_64_twiddles(&self) -> Option<&[Complex<F>; 56]> {
        match &self.kind {
            PlanKind::Fixed64 { twiddles } => Some(twiddles),
            _ => None,
        }
    }

    /// Internal twiddle accessor for fused 256-point real FFT codelets.
    #[inline]
    pub(crate) fn fixed_128_twiddles(&self) -> Option<&[Complex<F>; 112]> {
        match &self.kind {
            PlanKind::Fixed128 { twiddles } => Some(twiddles),
            _ => None,
        }
    }
}
