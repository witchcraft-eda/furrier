//! Classical analog low-pass filter prototypes (Butterworth, Chebyshev I/II, Elliptic, Bessel).

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::{LN_10, PI};

use broomstick_complex::Complex64;
use broomstick_core::{Elementary, Float};

use crate::SpectralError;

use super::{FilterBand, IirDesign};

pub(super) struct Zpk {
    pub(super) zeros: Vec<Complex64>,
    pub(super) poles: Vec<Complex64>,
    pub(super) gain: f64,
}

pub(super) fn validate_iir_spec(
    design: IirDesign,
    order: usize,
    band: FilterBand,
    sample_rate_hz: f64,
) -> Result<(), SpectralError> {
    if order == 0 {
        return Err(SpectralError::InvalidParameter {
            message: "IIR filter order must be at least 1".into(),
        });
    }

    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "sample_rate_hz must be positive and finite".into(),
        });
    }

    let nyq = 0.5 * sample_rate_hz;

    match band {
        FilterBand::Lowpass(fc) | FilterBand::Highpass(fc) => {
            if !fc.is_finite() || fc <= 0.0 || fc >= nyq {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "cutoff frequency {fc} Hz must lie strictly inside (0, {nyq})"
                    ),
                });
            }
        }
        FilterBand::Bandpass { low_hz, high_hz } | FilterBand::Bandstop { low_hz, high_hz } => {
            if !low_hz.is_finite()
                || !high_hz.is_finite()
                || low_hz <= 0.0
                || low_hz >= high_hz
                || high_hz >= nyq
            {
                return Err(SpectralError::InvalidParameter {
                    message: format!(
                        "band edges ({low_hz}, {high_hz}) Hz must satisfy 0 < low_hz < high_hz < {nyq}"
                    ),
                });
            }
        }
    }

    match design {
        IirDesign::Butterworth | IirDesign::Bessel => {}
        IirDesign::Chebyshev1 { ripple_db } => {
            if !ripple_db.is_finite() || ripple_db <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Chebyshev Type I ripple_db must be positive and finite".into(),
                });
            }
        }
        IirDesign::Chebyshev2 { stop_atten_db } => {
            if !stop_atten_db.is_finite() || stop_atten_db <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "Chebyshev Type II stop_atten_db must be positive and finite".into(),
                });
            }
        }
        IirDesign::Elliptic {
            ripple_db,
            stop_atten_db,
        } => {
            if !ripple_db.is_finite()
                || ripple_db <= 0.0
                || !stop_atten_db.is_finite()
                || stop_atten_db <= ripple_db
            {
                return Err(SpectralError::InvalidParameter {
                    message: "Elliptic filter requires finite 0 < ripple_db < stop_atten_db".into(),
                });
            }
        }
    }

    Ok(())
}

/// Compute `Re(prod(num_factors) / prod(den_factors))` with interleaved scaling so large
/// orders remain well within `f64` exponent range.
pub(super) fn interleaved_real_ratio(num_factors: &[Complex64], den_factors: &[Complex64]) -> f64 {
    let mut acc = Complex64::ONE;
    let common = num_factors.len().min(den_factors.len());

    for (&n, &d) in num_factors.iter().zip(den_factors.iter()) {
        acc *= n / d;
    }

    for &f in &num_factors[common..] {
        acc *= f;
    }

    for &f in &den_factors[common..] {
        acc /= f;
    }

    acc.re
}

pub(super) fn butterworth_prototype(order: usize) -> Zpk {
    let mut poles = Vec::with_capacity(order);
    let denom = (2 * order) as f64;

    for m in 0..order {
        let angle_pi = ((2 * m + order + 1) as f64) / denom;
        let (sin_t, cos_t) = Float::sin_cos_pi(angle_pi);
        poles.push(Complex64::new(cos_t, sin_t));
    }

    Zpk {
        zeros: Vec::new(),
        poles,
        gain: 1.0,
    }
}

pub(super) fn chebyshev1_prototype(order: usize, ripple_db: f64) -> Result<Zpk, SpectralError> {
    let eps_sq = Elementary::exp_m1(0.1 * ripple_db * LN_10);

    if !eps_sq.is_finite() || eps_sq <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type I ripple_db overflows f64 range".into(),
        });
    }

    let eps = Elementary::sqrt(eps_sq);
    let mu = Elementary::asinh(1.0 / eps) / (order as f64);
    let sinh_mu = Elementary::sinh(mu);
    let cosh_mu = Elementary::cosh(mu);

    let mut poles = Vec::with_capacity(order);
    let mut neg_poles = Vec::with_capacity(order);
    let denom = (2 * order) as f64;

    for m in 0..order {
        let angle_pi = ((2 * m + 1) as f64) / denom;
        let (sin_phi, cos_phi) = Float::sin_cos_pi(angle_pi);
        let p = Complex64::new(-sinh_mu * sin_phi, cosh_mu * cos_phi);
        poles.push(p);
        neg_poles.push(-p);
    }

    let prod_neg_p = interleaved_real_ratio(&neg_poles, &[]);
    let dc_gain = if order.is_multiple_of(2) {
        1.0 / Elementary::sqrt(1.0 + eps_sq)
    } else {
        1.0
    };
    let gain = prod_neg_p * dc_gain;

    if !gain.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type I prototype gain overflowed f64".into(),
        });
    }

    Ok(Zpk {
        zeros: Vec::new(),
        poles,
        gain,
    })
}

pub(super) fn chebyshev2_prototype(order: usize, stop_atten_db: f64) -> Result<Zpk, SpectralError> {
    let inv_de_sq = Elementary::exp_m1(0.1 * stop_atten_db * LN_10);

    if !inv_de_sq.is_finite() || inv_de_sq <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type II stop_atten_db overflows f64 range".into(),
        });
    }

    let inv_de = Elementary::sqrt(inv_de_sq);
    let mu = Elementary::asinh(inv_de) / (order as f64);
    let sinh_mu = Elementary::sinh(mu);
    let cosh_mu = Elementary::cosh(mu);

    let denom = (2 * order) as f64;
    let half = order / 2;

    let mut zeros = Vec::with_capacity(2 * half);
    let mut neg_zeros = Vec::with_capacity(2 * half);

    for m in 0..half {
        let angle_pi = ((2 * m + 1) as f64) / denom;
        let cos_phi = Float::cos_pi(angle_pi);
        let imag = 1.0 / cos_phi;
        let z_pos = Complex64::new(0.0, imag);
        let z_neg = Complex64::new(0.0, -imag);

        zeros.push(z_pos);
        zeros.push(z_neg);
        neg_zeros.push(-z_pos);
        neg_zeros.push(-z_neg);
    }

    let mut poles = Vec::with_capacity(order);
    let mut neg_poles = Vec::with_capacity(order);

    for m in 0..order {
        let angle_pi = ((2 * m + 1) as f64) / denom;
        let (sin_phi, cos_phi) = Float::sin_cos_pi(angle_pi);
        let p_inv = Complex64::new(-sinh_mu * sin_phi, cosh_mu * cos_phi);
        let p = p_inv.recip();

        poles.push(p);
        neg_poles.push(-p);
    }

    let gain = interleaved_real_ratio(&neg_poles, &neg_zeros);

    if !gain.is_finite() || gain <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Chebyshev Type II prototype gain is non-finite".into(),
        });
    }

    Ok(Zpk { zeros, poles, gain })
}

/// Arithmetic-geometric mean `AGM(a0, b0)` for positive `a0, b0`.
fn agm(a0: f64, b0: f64) -> f64 {
    let mut a = a0;
    let mut b = b0;

    for _ in 0..64 {
        let next_a = f64::midpoint(a, b);
        let next_b = Elementary::sqrt(a * b);

        if (next_a - next_b).abs() <= 1e-15 * next_a {
            return next_a;
        }

        a = next_a;
        b = next_b;
    }

    f64::midpoint(a, b)
}

/// Compute elliptic modulus from nome `q in (0, exp(-pi)]` via rapidly convergent theta series.
fn modulus_from_nome(q: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;

    for m in 0_i32..10 {
        let term_n = Elementary::powi(q, m * (m + 1));
        num += term_n;

        if m >= 1 {
            den += Elementary::powi(q, m * m);
        }

        if term_n <= 1e-20 * num {
            break;
        }
    }

    let ratio = num / (1.0 + 2.0 * den);

    4.0 * Elementary::sqrt(q) * ratio * ratio
}

/// Incomplete elliptic integral of the first kind `F(phi, k)` given complementary modulus `kp = sqrt(1 - k^2)`.
fn elliptic_inc_f(phi: f64, kp: f64) -> f64 {
    if phi == 0.0 {
        return 0.0;
    }

    if kp <= 0.0 {
        return Elementary::asinh(Elementary::tan(phi));
    }

    let mut a = 1.0;
    let mut b = kp;
    let mut angle = phi;
    let mut scale = 1.0;

    for _ in 0..64 {
        let mut cycles = Float::floor(angle / PI);
        let mut rem = angle - cycles * PI;

        if rem < 0.0 {
            rem += PI;
            cycles -= 1.0;
        } else if rem >= PI {
            rem -= PI;
            cycles += 1.0;
        }

        let (s, c) = Elementary::sin_cos(rem);
        let delta = Float::atan2(b * s, a * c);
        angle = angle + cycles * PI + delta;

        let next_a = f64::midpoint(a, b);
        let next_b = Elementary::sqrt(a * b);
        scale *= 0.5;

        if (next_a - next_b).abs() <= 1e-15 * next_a {
            return angle * scale / next_a;
        }

        a = next_a;
        b = next_b;
    }

    angle * scale / a
}

/// Real Jacobi elliptic functions `(sn, cn, dn)` at `(u, k)` given both `k` and `kp = sqrt(1 - k^2)`.
fn jacobi_sn_cn_dn(u: f64, k: f64, kp: f64) -> (f64, f64, f64) {
    if u == 0.0 {
        return (0.0, 1.0, 1.0);
    }

    if k <= 0.0 {
        let (s, c) = Elementary::sin_cos(u);
        return (s, c, 1.0);
    }

    if kp <= 0.0 {
        let th = Elementary::tanh(u);
        let sech = 1.0 / Elementary::cosh(u);
        return (th, sech, sech);
    }

    let mut a_seq = [0.0_f64; 32];
    let mut c_seq = [0.0_f64; 32];

    let mut a = 1.0;
    let mut b = kp;
    let mut c = k;
    let mut steps = 0_usize;

    a_seq[0] = a;
    c_seq[0] = c;

    for m in 1..32 {
        let next_a = f64::midpoint(a, b);
        let next_b = Elementary::sqrt(a * b);
        let next_c = (c * c) / (4.0 * next_a);

        a_seq[m] = next_a;
        c_seq[m] = next_c;
        steps = m;

        if next_c <= 1e-16 * next_a {
            break;
        }

        a = next_a;
        b = next_b;
        c = next_c;
    }

    let pow2 = Elementary::powi(2.0, steps as i32);
    let mut phi = pow2 * a_seq[steps] * u;

    for m in (1..=steps).rev() {
        let arg = ((c_seq[m] / a_seq[m]) * Elementary::sin(phi)).clamp(-1.0, 1.0);
        phi = f64::midpoint(phi, Elementary::asin(arg));
    }

    let (sn, cn) = Elementary::sin_cos(phi);
    let dn = Elementary::sqrt(kp * kp + (k * cn) * (k * cn));

    (sn, cn, dn)
}

pub(super) fn elliptic_prototype(
    order: usize,
    ripple_db: f64,
    stop_atten_db: f64,
) -> Result<Zpk, SpectralError> {
    let eps_p_sq = Elementary::exp_m1(0.1 * ripple_db * LN_10);
    let eps_s_sq = Elementary::exp_m1(0.1 * stop_atten_db * LN_10);

    if !eps_p_sq.is_finite() || !eps_s_sq.is_finite() || eps_p_sq <= 0.0 || eps_s_sq <= eps_p_sq {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic filter ripple/attenuation parameters exceed f64 range".into(),
        });
    }

    let eps_p = Elementary::sqrt(eps_p_sq);
    let eps_s = Elementary::sqrt(eps_s_sq);

    if order == 1 {
        let pole = -1.0 / eps_p;

        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(pole, 0.0)],
            gain: -pole,
        });
    }

    let k1 = eps_p / eps_s;
    let diff_sq = (1.0 + eps_p_sq) * Elementary::exp_m1(0.1 * (stop_atten_db - ripple_db) * LN_10);
    let k1p = Elementary::sqrt((diff_sq / eps_s_sq).clamp(0.0, 1.0));

    if k1 <= 0.0 || k1p <= 0.0 || !k1.is_finite() || !k1p.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic filter discrimination factor underflowed f64".into(),
        });
    }

    let agm_k1 = agm(1.0, k1);
    let agm_k1p = agm(1.0, k1p);
    let k1_prime_complete = 0.5 * PI / agm_k1;

    // Degree equation: K(k) / K'(k) = order * K(k1) / K'(k1) = order * agm(1, k1) / agm(1, k1').
    let ratio = (order as f64) * agm_k1 / agm_k1p;

    let (k, kp) = if ratio <= 1.0 {
        let q = Elementary::exp(-PI / ratio);
        let k_val = modulus_from_nome(q).clamp(0.0, 1.0);
        let kp_val = Elementary::sqrt(((1.0 - k_val) * (1.0 + k_val)).max(0.0));
        (k_val, kp_val)
    } else {
        let qp = Elementary::exp(-PI * ratio);
        let kp_val = modulus_from_nome(qp).clamp(0.0, 1.0);
        let k_val = Elementary::sqrt(((1.0 - kp_val) * (1.0 + kp_val)).max(0.0));
        (k_val, kp_val)
    };

    if k <= 1e-150 || kp <= 1e-150 || !k.is_finite() || !kp.is_finite() {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic filter selectivity exceeds f64 precision".into(),
        });
    }

    let k_complete = 0.5 * PI / agm(1.0, kp);
    let kp_complete = 0.5 * PI / agm(1.0, k);

    // Solve sc(y, k1') = 1 / eps_p  <=>  y = F(atan(1 / eps_p), k1'),
    // then map to w0 = y * K'(k) / K'(k1).
    let phi0 = Elementary::atan(1.0 / eps_p);
    let y = elliptic_inc_f(phi0, k1);
    let w0 = y * (kp_complete / k1_prime_complete);

    let (sb, cb, db) = jacobi_sn_cn_dn(w0, kp, k);
    let k_sq = k * k;
    let kp_sq = kp * kp;

    let half = order / 2;
    let mut zeros = Vec::with_capacity(2 * half);
    let mut neg_zeros = Vec::with_capacity(2 * half);
    let mut poles = Vec::with_capacity(order);
    let mut neg_poles = Vec::with_capacity(order);

    for i in 0..half {
        let u = ((2 * i + 1) as f64) / (order as f64);
        let (sa, ca, da) = jacobi_sn_cn_dn(u * k_complete, k, kp);

        let zeta = ca / da;
        let z_imag = 1.0 / (k * zeta);
        let z_pos = Complex64::new(0.0, z_imag);
        let z_neg = Complex64::new(0.0, -z_imag);

        zeros.push(z_pos);
        zeros.push(z_neg);
        neg_zeros.push(-z_pos);
        neg_zeros.push(-z_neg);

        let denom = kp_sq * cb * cb + k_sq * ca * ca;
        let p_re = -(kp_sq * sa * sb * cb) / denom;
        let p_im = (ca * da * db) / denom;
        let p_pos = Complex64::new(p_re, p_im);
        let p_neg = Complex64::new(p_re, -p_im);

        poles.push(p_pos);
        poles.push(p_neg);
        neg_poles.push(-p_pos);
        neg_poles.push(-p_neg);
    }

    if !order.is_multiple_of(2) {
        let p0 = Complex64::new(-sb / cb, 0.0);
        poles.push(p0);
        neg_poles.push(-p0);
    }

    let dc_gain = if order.is_multiple_of(2) {
        1.0 / Elementary::sqrt(1.0 + eps_p_sq)
    } else {
        1.0
    };
    let gain = dc_gain * interleaved_real_ratio(&neg_poles, &neg_zeros);

    if !gain.is_finite() || gain <= 0.0 {
        return Err(SpectralError::InvalidParameter {
            message: "Elliptic prototype synthesis produced a non-finite gain".into(),
        });
    }

    Ok(Zpk { zeros, poles, gain })
}

pub(super) fn bessel_prototype(order: usize) -> Result<Zpk, SpectralError> {
    if order == 1 {
        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(-1.0, 0.0)],
            gain: 1.0,
        });
    }

    if order == 2 {
        let re = -0.5 * Elementary::sqrt(3.0);

        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(re, 0.5), Complex64::new(re, -0.5)],
            gain: 1.0,
        });
    }

    // Build phase-normalized monic reverse Bessel polynomial:
    //   theta_N(s) = sum_{k=0}^N a_k s^k,  a_k = (2N - k)! / (2^(N - k) k! (N - k)!)
    // Rescaled via s = a_0^(1/N) * s_tilde so both leading and constant terms equal 1.
    let mut ln_a = vec![0.0_f64; order + 1];

    for k in (1..=order).rev() {
        let num = ((2 * order - k + 1) * k) as f64;
        let den = (2 * (order - k + 1)) as f64;
        ln_a[k - 1] = ln_a[k] + Elementary::ln(num) - Elementary::ln(den);
    }

    let ln_alpha = ln_a[0] / (order as f64);
    let mut coeffs = vec![0.0_f64; order + 1];

    for k in 0..=order {
        let c = Elementary::exp(ln_a[k] - ((order - k) as f64) * ln_alpha);

        if !c.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: format!("Bessel filter order {order} exceeds f64 coefficient range"),
            });
        }

        coeffs[k] = c;
    }

    coeffs[0] = 1.0;
    coeffs[order] = 1.0;

    // Initialize Aberth–Ehrlich roots on the LHP Butterworth semicircle.
    let mut roots = Vec::with_capacity(order);
    let denom = (2 * order) as f64;

    for m in 0..order {
        let angle_pi = ((2 * m + order + 1) as f64) / denom;
        let (s, c) = Float::sin_cos_pi(angle_pi);
        roots.push(Complex64::new(c, s));
    }

    for _ in 0..250 {
        let mut max_step = 0.0_f64;

        for i in 0..order {
            let z = roots[i];
            let mut p_val = Complex64::new(coeffs[order], 0.0);
            let mut dp_val = Complex64::ZERO;

            for k in (0..order).rev() {
                dp_val = dp_val * z + p_val;
                p_val = p_val * z + Complex64::new(coeffs[k], 0.0);
            }

            if p_val.norm() == 0.0 {
                continue;
            }

            let newton = p_val / dp_val;
            let mut repulsion = Complex64::ZERO;

            for (j, &rj) in roots.iter().enumerate() {
                if j != i {
                    let diff = z - rj;
                    if diff.norm_sqr() > 0.0 {
                        repulsion += diff.recip();
                    }
                }
            }

            let step = newton / (Complex64::ONE - newton * repulsion);

            if !step.is_finite() {
                return Err(SpectralError::InvalidParameter {
                    message: format!("Bessel polynomial root-finding diverged at order {order}"),
                });
            }

            roots[i] = z - step;
            let rel = step.norm() / roots[i].norm().max(1.0);
            if rel > max_step {
                max_step = rel;
            }
        }

        if max_step <= 1e-15 {
            break;
        }
    }

    // Polish any real root (odd order) and verify strict LHP stability.
    let mut neg_poles = Vec::with_capacity(order);

    for r in &mut roots {
        if r.im.abs() <= 1e-11 * r.norm().max(1.0) {
            let mut x = r.re;

            for _ in 0..6 {
                let mut pv = coeffs[order];
                let mut dpv = 0.0;

                for k in (0..order).rev() {
                    dpv = dpv * x + pv;
                    pv = pv * x + coeffs[k];
                }

                if dpv.abs() > 0.0 {
                    x -= pv / dpv;
                }
            }

            *r = Complex64::new(x, 0.0);
        }

        if !r.is_finite() || r.re >= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: format!("Bessel root-finding failed to stabilize at order {order}"),
            });
        }

        neg_poles.push(-*r);
    }

    let gain = interleaved_real_ratio(&neg_poles, &[]);

    Ok(Zpk {
        zeros: Vec::new(),
        poles: roots,
        gain,
    })
}
