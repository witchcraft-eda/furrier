//! Analog frequency-band transformation, bilinear mapping, and nearest-pole-zero SOS pairing.

use alloc::vec;
use alloc::vec::Vec;

use broomstick_complex::Complex64;
use broomstick_core::{Elementary, Float};

use crate::SpectralError;

use super::prototypes::{Zpk, interleaved_real_ratio};
use super::{FilterBand, SosSection};

/// Stable roots of `s^2 - 2 * half_b * s + wo_sq = 0`.
fn solve_band_quadratic(half_b: Complex64, wo_sq: f64) -> (Complex64, Complex64) {
    let disc = (half_b * half_b - wo_sq).sqrt();

    if half_b.norm_sqr() == 0.0 {
        let wo = Elementary::sqrt(wo_sq);
        return (Complex64::new(0.0, wo), Complex64::new(0.0, -wo));
    }

    let dot = half_b.re * disc.re + half_b.im * disc.im;
    let signed_disc = if dot >= 0.0 { disc } else { -disc };
    let s1 = half_b + signed_disc;
    let s2 = Complex64::new(wo_sq, 0.0) / s1;

    (s1, s2)
}

pub(super) fn transform_analog_band(
    proto: Zpk,
    band: FilterBand,
    sample_rate_hz: f64,
) -> Result<Zpk, SpectralError> {
    let deg = proto.poles.len().saturating_sub(proto.zeros.len());

    match band {
        FilterBand::Lowpass(fc) => {
            let wo = Float::tan_pi(fc / sample_rate_hz);
            let zeros = proto.zeros.into_iter().map(|z| z * wo).collect();
            let poles = proto.poles.into_iter().map(|p| p * wo).collect();
            let gain = proto.gain * Elementary::powi(wo, deg as i32);

            Ok(Zpk { zeros, poles, gain })
        }

        FilterBand::Highpass(fc) => {
            let wo = Float::tan_pi(fc / sample_rate_hz);
            let neg_z: Vec<Complex64> = proto.zeros.iter().map(|&z| -z).collect();
            let neg_p: Vec<Complex64> = proto.poles.iter().map(|&p| -p).collect();

            let mut zeros = Vec::with_capacity(proto.poles.len());
            for &z in &proto.zeros {
                zeros.push(Complex64::new(wo, 0.0) / z);
            }
            for _ in 0..deg {
                zeros.push(Complex64::ZERO);
            }

            let poles = proto
                .poles
                .iter()
                .map(|&p| Complex64::new(wo, 0.0) / p)
                .collect();
            let gain = proto.gain * interleaved_real_ratio(&neg_z, &neg_p);

            Ok(Zpk { zeros, poles, gain })
        }

        FilterBand::Bandpass { low_hz, high_hz } => {
            let w1 = Float::tan_pi(low_hz / sample_rate_hz);
            let w2 = Float::tan_pi(high_hz / sample_rate_hz);
            let bw = w2 - w1;
            let wo_sq = w1 * w2;

            let mut zeros = Vec::with_capacity(2 * proto.zeros.len() + deg);
            for &z in &proto.zeros {
                let (s1, s2) = solve_band_quadratic(z * (0.5 * bw), wo_sq);
                zeros.push(s1);
                zeros.push(s2);
            }
            for _ in 0..deg {
                zeros.push(Complex64::ZERO);
            }

            let mut poles = Vec::with_capacity(2 * proto.poles.len());
            for &p in &proto.poles {
                let (s1, s2) = solve_band_quadratic(p * (0.5 * bw), wo_sq);
                poles.push(s1);
                poles.push(s2);
            }

            let gain = proto.gain * Elementary::powi(bw, deg as i32);

            Ok(Zpk { zeros, poles, gain })
        }

        FilterBand::Bandstop { low_hz, high_hz } => {
            let w1 = Float::tan_pi(low_hz / sample_rate_hz);
            let w2 = Float::tan_pi(high_hz / sample_rate_hz);
            let bw = w2 - w1;
            let wo_sq = w1 * w2;
            let wo = Elementary::sqrt(wo_sq);

            let neg_z: Vec<Complex64> = proto.zeros.iter().map(|&z| -z).collect();
            let neg_p: Vec<Complex64> = proto.poles.iter().map(|&p| -p).collect();

            let mut zeros = Vec::with_capacity(2 * proto.poles.len());
            for &z in &proto.zeros {
                let half_b = Complex64::new(0.5 * bw, 0.0) / z;
                let (s1, s2) = solve_band_quadratic(half_b, wo_sq);
                zeros.push(s1);
                zeros.push(s2);
            }
            for _ in 0..deg {
                zeros.push(Complex64::new(0.0, wo));
                zeros.push(Complex64::new(0.0, -wo));
            }

            let mut poles = Vec::with_capacity(2 * proto.poles.len());
            for &p in &proto.poles {
                let half_b = Complex64::new(0.5 * bw, 0.0) / p;
                let (s1, s2) = solve_band_quadratic(half_b, wo_sq);
                poles.push(s1);
                poles.push(s2);
            }

            let gain = proto.gain * interleaved_real_ratio(&neg_z, &neg_p);

            Ok(Zpk { zeros, poles, gain })
        }
    }
}

/// Bilinear mapping `s = (z - 1) / (z + 1)  <=>  z = (1 + s) / (1 - s)`.
pub(super) fn bilinear_zpk(analog: Zpk) -> Result<Zpk, SpectralError> {
    let deg = analog.poles.len().saturating_sub(analog.zeros.len());

    let mut num_factors = Vec::with_capacity(analog.zeros.len());
    let mut den_factors = Vec::with_capacity(analog.poles.len());
    let mut zeros = Vec::with_capacity(analog.poles.len());
    let mut poles = Vec::with_capacity(analog.poles.len());

    for &z in &analog.zeros {
        let one_minus_z = Complex64::ONE - z;
        num_factors.push(one_minus_z);
        zeros.push((Complex64::ONE + z) / one_minus_z);
    }

    for _ in 0..deg {
        zeros.push(Complex64::new(-1.0, 0.0));
    }

    for &p in &analog.poles {
        let one_minus_p = Complex64::ONE - p;
        den_factors.push(one_minus_p);
        poles.push((Complex64::ONE + p) / one_minus_p);
    }

    let gain = analog.gain * interleaved_real_ratio(&num_factors, &den_factors);

    if !gain.is_finite()
        || zeros.iter().any(|z| !z.is_finite())
        || poles.iter().any(|p| !p.is_finite())
    {
        return Err(SpectralError::InvalidParameter {
            message: "bilinear transform produced non-finite zeros, poles, or gain".into(),
        });
    }

    Ok(Zpk { zeros, poles, gain })
}

/// Partition a conjugate-symmetric multiset of roots into real values and upper-half-plane
/// complex conjugate representatives, guaranteeing `reals.len() + 2 * pairs.len() == roots.len()`.
fn split_real_and_pairs(roots: &[Complex64]) -> (Vec<f64>, Vec<Complex64>) {
    let mut used = vec![false; roots.len()];
    let mut pairs = Vec::new();
    let mut reals = Vec::new();

    // Match largest-|im| complex roots with their closest conjugate partner first.
    let mut order: Vec<usize> = (0..roots.len()).collect();
    order.sort_by(|&i, &j| {
        roots[j]
            .im
            .abs()
            .total_cmp(&roots[i].im.abs())
            .then_with(|| roots[i].re.total_cmp(&roots[j].re))
    });

    for &i in &order {
        if used[i] {
            continue;
        }

        let r = roots[i];
        let tol = 1e-10 * r.norm().max(1.0);

        if r.im.abs() <= tol {
            used[i] = true;
            reals.push(r.re);
            continue;
        }

        let target = r.conj();
        let mut best_j = None;
        let mut best_dist = f64::INFINITY;

        for (j, &cand) in roots.iter().enumerate() {
            if j == i || used[j] {
                continue;
            }

            let dist = (cand - target).norm();
            if dist < best_dist {
                best_dist = dist;
                best_j = Some(j);
            }
        }

        if let Some(j) = best_j
            && best_dist <= 1e-5 * r.norm().max(1.0)
        {
            let partner = roots[j];
            used[i] = true;
            used[j] = true;
            pairs.push(Complex64::new(
                f64::midpoint(r.re, partner.re),
                f64::midpoint(r.im.abs(), partner.im.abs()),
            ));
        } else {
            used[i] = true;
            reals.push(r.re);
        }
    }

    (reals, pairs)
}

fn pop_closest_real(reals: &mut Vec<f64>, target: Complex64) -> f64 {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;

    for (i, &r) in reals.iter().enumerate() {
        let dist = (Complex64::new(r, 0.0) - target).norm_sqr();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }

    reals.swap_remove(best_idx)
}

fn pop_closest_pair(pairs: &mut Vec<Complex64>, target: Complex64) -> Complex64 {
    let mut best_idx = 0;
    let mut best_dist = f64::INFINITY;

    for (i, &z) in pairs.iter().enumerate() {
        let dist = (z - target).norm_sqr();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }

    pairs.swap_remove(best_idx)
}

fn pair_zeros_for_pole(
    pole: Complex64,
    z_reals: &mut Vec<f64>,
    z_pairs: &mut Vec<Complex64>,
) -> (f64, f64) {
    let min_real_dist = z_reals
        .iter()
        .map(|&r| (Complex64::new(r, 0.0) - pole).norm())
        .fold(f64::INFINITY, f64::min);

    let min_pair_dist = z_pairs
        .iter()
        .map(|&z| (z - pole).norm())
        .fold(f64::INFINITY, f64::min);

    let use_pair = !z_pairs.is_empty() && (z_reals.len() < 2 || min_pair_dist <= min_real_dist);

    if use_pair {
        let z = pop_closest_pair(z_pairs, pole);
        (-2.0 * z.re, z.norm_sqr())
    } else {
        let z1 = pop_closest_real(z_reals, pole);
        let z2 = pop_closest_real(z_reals, pole);
        (-(z1 + z2), z1 * z2)
    }
}

/// Convert digital ZPK to cascaded normalized SOS sections using nearest pole-zero pairing,
/// ordered from lowest-Q (first) to highest-Q (last).
pub(super) fn zpk2sos(zpk: &Zpk) -> Result<Vec<SosSection<f64>>, SpectralError> {
    let n_poles = zpk.poles.len();

    if n_poles == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "zpk2sos requires at least one pole".into(),
        });
    }

    let (mut z_reals, mut z_pairs) = split_real_and_pairs(&zpk.zeros);
    let (mut p_reals, mut p_pairs) = split_real_and_pairs(&zpk.poles);

    while z_reals.len() + 2 * z_pairs.len() < n_poles {
        z_reals.push(0.0);
    }

    let n_sections = n_poles.div_ceil(2);
    let mut sections = vec![
        SosSection {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
        n_sections
    ];

    let start_sec = if !n_poles.is_multiple_of(2) {
        if p_reals.is_empty() || z_reals.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "odd-order digital filter lacks matching real pole/zero".into(),
            });
        }

        // Place the real pole farthest from the unit circle in section 0 as a 1st-order stage.
        let mut far_idx = 0;
        let mut far_dist = -1.0_f64;

        for (i, &p) in p_reals.iter().enumerate() {
            let d = (1.0 - p.abs()).abs();
            if d > far_dist {
                far_dist = d;
                far_idx = i;
            }
        }

        let p0 = p_reals.swap_remove(far_idx);
        let z0 = pop_closest_real(&mut z_reals, Complex64::new(p0, 0.0));

        sections[0] = SosSection {
            b0: 1.0,
            b1: -z0,
            b2: 0.0,
            a1: -p0,
            a2: 0.0,
        };

        1
    } else {
        0
    };

    // Fill sections from highest index (closest to unit circle / highest Q) down to start_sec.
    for sec in (start_sec..n_sections).rev() {
        let best_pair = p_pairs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, (1.0 - p.norm()).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1));

        let best_real = p_reals
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, (1.0 - p.abs()).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1));

        let pick_complex = match (best_pair, best_real) {
            (Some((_, dp)), Some((_, dr))) => dp <= dr,
            (Some(_), None) => true,
            _ => false,
        };

        if pick_complex {
            let idx = best_pair.map_or(0, |(i, _)| i);
            let p = p_pairs.swap_remove(idx);
            let (b1, b2) = pair_zeros_for_pole(p, &mut z_reals, &mut z_pairs);

            sections[sec] = SosSection {
                b0: 1.0,
                b1,
                b2,
                a1: -2.0 * p.re,
                a2: p.norm_sqr(),
            };
        } else {
            let idx1 = best_real.map_or(0, |(i, _)| i);
            let p1 = p_reals.swap_remove(idx1);

            let idx2 = p_reals
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (1.0 - a.abs()).abs().total_cmp(&(1.0 - b.abs()).abs()))
                .map_or(0, |(i, _)| i);
            let p2 = p_reals.swap_remove(idx2);

            let (b1, b2) = if z_reals.len() >= 2 && z_pairs.is_empty() {
                let z1 = pop_closest_real(&mut z_reals, Complex64::new(p1, 0.0));
                let z2 = pop_closest_real(&mut z_reals, Complex64::new(p2, 0.0));
                (-(z1 + z2), z1 * z2)
            } else {
                pair_zeros_for_pole(
                    Complex64::new(f64::midpoint(p1, p2), 0.0),
                    &mut z_reals,
                    &mut z_pairs,
                )
            };

            sections[sec] = SosSection {
                b0: 1.0,
                b1,
                b2,
                a1: -(p1 + p2),
                a2: p1 * p2,
            };
        }
    }

    sections[0].b0 *= zpk.gain;
    sections[0].b1 *= zpk.gain;
    sections[0].b2 *= zpk.gain;

    Ok(sections)
}
