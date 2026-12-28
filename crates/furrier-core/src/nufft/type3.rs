//! 1D, 2D, and 3D Type-3 Non-Uniform FFT entrypoints and axis-scaling helpers.

use super::*;

/// Bounding-box metadata for one coordinate/frequency axis of a Type-3 transform.
struct AxisSpan {
    x0: f64,
    half_x: f64,
    s0: f64,
    half_s: f64,
}

impl AxisSpan {
    fn from_slices<F: Float>(x: &[F], s: &[F]) -> Result<Self, FftError> {
        let mut x_min = x[0].to_f64();
        let mut x_max = x_min;
        for &xj in &x[1..] {
            let v = xj.to_f64();
            x_min = x_min.min(v);
            x_max = x_max.max(v);
        }

        let mut s_min = s[0].to_f64();
        let mut s_max = s_min;
        for &sk in &s[1..] {
            let v = sk.to_f64();
            s_min = s_min.min(v);
            s_max = s_max.max(v);
        }

        let x0 = 0.5 * x_min + 0.5 * x_max;
        let half_x = 0.5 * (x_max - x_min);
        let s0 = 0.5 * s_min + 0.5 * s_max;
        let half_s = 0.5 * (s_max - s_min);

        if !x0.is_finite() || !half_x.is_finite() || !s0.is_finite() || !half_s.is_finite() {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 coordinate spans overflow finite f64 range".into(),
            });
        }

        Ok(Self {
            x0,
            half_x,
            s0,
            half_s,
        })
    }

    #[inline]
    fn is_active(&self) -> bool {
        self.half_x > 0.0 && self.half_s > 0.0
    }
}

/// Rescaling geometry for an active Type-3 axis (`half_x > 0` and `half_s > 0`).
struct Type3AxisScaling {
    n_mid: usize,
    center: f64,
    x_to_grid: f64,
    s_to_target: f64,
}

impl Type3AxisScaling {
    fn build(span: &AxisSpan, w: usize, oversample: f64) -> Result<Self, FftError> {
        let half_w = 0.5 * (w as f64);
        let space_bandwidth = span.half_x * span.half_s;
        let min_half = (oversample / PI) * space_bandwidth + half_w + 2.0;

        if !min_half.is_finite() || min_half > ((usize::MAX / 8) as f64) {
            return Err(FftError::SizeOverflow);
        }

        let half_n_mid = (Float::ceil(min_half) as usize).max(w + 2);
        let n_mid = half_n_mid.checked_mul(2).ok_or(FftError::SizeOverflow)?;

        let half_grid = (half_n_mid as f64) - half_w - 2.0;
        let gamma = ((n_mid as f64) / (2.0 * Elementary::sqrt(PI * oversample * half_grid)))
            * (Elementary::sqrt(span.half_x) / Elementary::sqrt(span.half_s));

        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 rescaling parameter underflowed or overflowed".into(),
            });
        }

        Ok(Self {
            n_mid,
            center: half_n_mid as f64,
            x_to_grid: (n_mid as f64) / (TAU * gamma),
            s_to_target: (TAU * gamma) / (n_mid as f64),
        })
    }
}

/// Borrowed source coordinates, bounding box, and target frequencies for one Type-3 axis.
#[derive(Clone, Copy)]
struct Type3Axis<'a, F> {
    x: &'a [F],
    span: &'a AxisSpan,
    s: &'a [F],
}

/// Direction, options, and stage tolerance divisor for a centered Type-3 kernel pass.
#[derive(Clone, Copy)]
struct Type3StageCfg {
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
}

/// Evaluate `sum_j c_shifted[j] * exp(i * σ * (s[k] - s0) * (x[j] - x0))` on a single active axis.
fn type3_1d_centered<F: Float>(
    axis: Type3Axis<'_, F>,
    c_shifted: &[Complex<F>],
    cfg: Type3StageCfg,
) -> Result<Vec<Complex<F>>, FftError> {
    let Type3Axis { x, span, s } = axis;
    let Type3StageCfg {
        direction,
        options,
        stage_tol_divisor,
    } = cfg;

    let stage_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let stage_opts = NufftOptions {
        tol: stage_tol,
        oversample: options.oversample,
    };

    let (w, beta) = choose_es_params(stage_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let inv_half_w = 2.0 / (w as f64);
    let sc = Type3AxisScaling::build(span, w, options.oversample)?;

    let mut g = vec![Complex::new(F::ZERO, F::ZERO); sc.n_mid];
    let mut weights = [F::ZERO; MAX_ES_WIDTH];

    for (&xj, &cj) in x.iter().zip(c_shifted.iter()) {
        let u_idx = (xj.to_f64() - span.x0) * sc.x_to_grid + sc.center;
        let i0_signed = Float::ceil(u_idx - half_w) as isize;
        let start = i0_signed.clamp(0, (sc.n_mid - w) as isize) as usize;
        let s0_off = (start as f64) - u_idx;

        eval_es_weights(s0_off, inv_half_w, beta, w, &mut weights);
        spread_complex_row(&mut g[start..start + w], cj, &weights[..w]);
    }

    let plan2 = NufftPlan1D::<F>::new(sc.n_mid, stage_opts)?;
    let mut y_targets = Vec::with_capacity(s.len());

    for &sk in s {
        y_targets.push(F::from_f64((sk.to_f64() - span.s0) * sc.s_to_target));
    }

    let mut out = plan2.type2(&y_targets, &g, direction)?;
    let quad = EsFourierQuad::new(beta);
    let xi_max = half_w * span.half_s * sc.s_to_target;
    let deconv_cheb = EsDeconvCheb::build(&quad, half_w, xi_max);

    for (dst, &sk) in out.iter_mut().zip(s.iter()) {
        let y_k = (sk.to_f64() - span.s0) * sc.s_to_target;
        let deconv = deconv_cheb.eval_deconv(half_w * y_k);
        *dst = Complex::new(
            F::from_f64(dst.re.to_f64() * deconv),
            F::from_f64(dst.im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// Evaluate `sum_j c_shifted[j] * exp(i * σ * (s'[k]*x'[j] + t'[k]*y'[j]))` on two active axes.
fn type3_2d_centered<F: Float>(
    axis0: Type3Axis<'_, F>,
    axis1: Type3Axis<'_, F>,
    c_shifted: &[Complex<F>],
    cfg: Type3StageCfg,
) -> Result<Vec<Complex<F>>, FftError> {
    let Type3Axis { x, span: span0, s } = axis0;
    let Type3Axis {
        x: y,
        span: span1,
        s: t,
    } = axis1;
    let Type3StageCfg {
        direction,
        options,
        stage_tol_divisor,
    } = cfg;

    let spread_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let plan_opts = NufftOptions {
        tol: plan_tol,
        oversample: options.oversample,
    };

    let (w, beta) = choose_es_params(spread_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let inv_half_w = 2.0 / (w as f64);

    let sc0 = Type3AxisScaling::build(span0, w, options.oversample)?;
    let sc1 = Type3AxisScaling::build(span1, w, options.oversample)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .ok_or(FftError::SizeOverflow)?;

    let mut g = vec![Complex::new(F::ZERO, F::ZERO); total_mid];
    let mut w0 = [F::ZERO; MAX_ES_WIDTH];
    let mut w1 = [F::ZERO; MAX_ES_WIDTH];

    for j in 0..x.len() {
        let u0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
        let u1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;

        let start0 =
            (Float::ceil(u0 - half_w) as isize).clamp(0, (sc0.n_mid - w) as isize) as usize;
        let start1 =
            (Float::ceil(u1 - half_w) as isize).clamp(0, (sc1.n_mid - w) as isize) as usize;

        eval_es_weights((start0 as f64) - u0, inv_half_w, beta, w, &mut w0);
        eval_es_weights((start1 as f64) - u1, inv_half_w, beta, w, &mut w1);

        let cj = c_shifted[j];

        for (m0, &wt0) in w0[..w].iter().enumerate() {
            let c_row = Complex::new(cj.re * wt0, cj.im * wt0);
            let row_base = (start0 + m0) * sc1.n_mid + start1;
            spread_complex_row(&mut g[row_base..row_base + w], c_row, &w1[..w]);
        }
    }

    let plan2 = NufftPlan2D::<F>::new(sc0.n_mid, sc1.n_mid, plan_opts)?;
    let mut y0_targets = Vec::with_capacity(s.len());
    let mut y1_targets = Vec::with_capacity(t.len());

    for k in 0..s.len() {
        y0_targets.push(F::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target));
        y1_targets.push(F::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target));
    }

    let mut out = plan2.type2(&y0_targets, &y1_targets, &g, direction)?;
    let quad = EsFourierQuad::new(beta);
    let xi_max0 = half_w * span0.half_s * sc0.s_to_target;
    let xi_max1 = half_w * span1.half_s * sc1.s_to_target;
    let deconv0 = EsDeconvCheb::build(&quad, half_w, xi_max0);
    let deconv1 = EsDeconvCheb::build(&quad, half_w, xi_max1);

    for k in 0..s.len() {
        let y0_k = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
        let y1_k = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
        let deconv = deconv0.eval_deconv(half_w * y0_k) * deconv1.eval_deconv(half_w * y1_k);

        out[k] = Complex::new(
            F::from_f64(out[k].re.to_f64() * deconv),
            F::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// One-shot 1D Type-3 NUFFT (non-uniform source points `x` to arbitrary target frequencies `targets`).
///
/// Computes:
///
/// ```text
/// f[k] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * targets[k] * x[j])
/// ```
///
/// where `σ = -1` for [`Direction::Forward`] and `σ = +1` for [`Direction::Inverse`],
/// using the Lee–Greengard / FINUFFT recentered ES-kernel decomposition.
///
/// ```rust
/// use furrier_core::{Complex64, Direction, nufft1d3};
///
/// let x = [10.0_f64, 10.7, 11.9, 13.2];
/// let c = [
///     Complex64::new(1.0, 0.0),
///     Complex64::new(0.5, -0.3),
///     Complex64::new(-0.2, 0.7),
///     Complex64::new(0.4, 0.1),
/// ];
/// let s = [-5.2_f64, -1.1, 0.4, 3.8, 7.5];
///
/// let out = nufft1d3(&x, &c, &s, Direction::Forward, 1e-10).unwrap();
/// assert_eq!(out.len(), s.len());
/// ```
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()`.
/// - [`FftError::InvalidParameter`] if `tol` is outside `(0, 1)` or any coordinate in `x`
///   or `targets` is non-finite.
/// - [`FftError::SizeOverflow`] if the required intermediate grid overflows `usize`.
pub fn nufft1d3<F: Float>(
    x: &[F],
    strengths: &[Complex<F>],
    targets: &[F],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    nufft1d3_with_options(x, strengths, targets, direction, NufftOptions::new(tol))
}

/// One-shot 1D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// See [`nufft1d3`] for the mathematical definition.
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x.len() != strengths.len()`.
/// - [`FftError::InvalidParameter`] if `options` is invalid or any coordinate in `x`
///   or `targets` is non-finite.
/// - [`FftError::SizeOverflow`] if the required intermediate grid overflows `usize`.
pub fn nufft1d3_with_options<F: Float>(
    x: &[F],
    strengths: &[Complex<F>],
    targets: &[F],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<F>>, FftError> {
    validate_options(options)?;

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        });
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(targets, "NUFFT target frequencies must be finite")?;

    if targets.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); targets.len()]);
    }

    let span = AxisSpan::from_slices(x, targets)?;

    // Degenerate case: zero source span or zero target span factors in O(M + K).
    if !span.is_active() {
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;

        for (&xj, &cj) in x.iter().zip(strengths.iter()) {
            let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
            let prod = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
            sum_re += prod.re;
            sum_im += prod.im;
        }

        let total = Complex::new(sum_re, sum_im);
        let mut out = Vec::with_capacity(targets.len());

        for &sk in targets {
            let z = total * cis_f64(sk.to_f64() * span.x0, direction);
            out.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
        }

        return Ok(out);
    }

    let mut c_shifted = Vec::with_capacity(x.len());
    for (&xj, &cj) in x.iter().zip(strengths.iter()) {
        let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
        let z = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
        c_shifted.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
    }

    let mut out = type3_1d_centered(
        Type3Axis {
            x,
            span: &span,
            s: targets,
        },
        &c_shifted,
        Type3StageCfg {
            direction,
            options,
            stage_tol_divisor: 2.0,
        },
    )?;

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let post = cis_f64(sk.to_f64() * span.x0, direction);
        let z = Complex::new(dst.re.to_f64(), dst.im.to_f64()) * post;
        *dst = Complex::new(F::from_f64(z.re), F::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot 2D Type-3 NUFFT (non-uniform `(x, y)` to arbitrary target frequencies `(s, t)`).
///
/// Computes:
///
/// ```text
/// f[k] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * (s[k] * x[j] + t[k] * y[j]))
/// ```
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x`, `y`, and `strengths` differ in length, or `s.len() != t.len()`.
/// - [`FftError::InvalidParameter`] if `tol` is outside `(0, 1)` or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
pub fn nufft2d3<F: Float>(
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    nufft2d3_with_options(x, y, strengths, s, t, direction, NufftOptions::new(tol))
}

/// One-shot 2D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// See [`nufft2d3`] for the mathematical definition.
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if `x`, `y`, and `strengths` differ in length, or `s.len() != t.len()`.
/// - [`FftError::InvalidParameter`] if `options` is invalid or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
pub fn nufft2d3_with_options<F: Float>(
    x: &[F],
    y: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<F>>, FftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        });
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        });
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;

    // Pre-phase-shift sources by exp(i * σ * (s0 * x' + t0 * y')).
    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0) + span1.s0 * (y[j].to_f64() - span1.x0);
        let z = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(F::from_f64(z.re), F::from_f64(z.im)));
    }

    let axis0 = Type3Axis { x, span: &span0, s };
    let axis1 = Type3Axis {
        x: y,
        span: &span1,
        s: t,
    };
    let cfg_1d = Type3StageCfg {
        direction,
        options,
        stage_tol_divisor: 2.0,
    };
    let cfg_2d = Type3StageCfg {
        direction,
        options,
        stage_tol_divisor: 4.0,
    };

    let mut out = match (span0.is_active(), span1.is_active()) {
        (false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &z in &c_shifted {
                sum_re += z.re.to_f64();
                sum_im += z.im.to_f64();
            }
            vec![Complex::new(F::from_f64(sum_re), F::from_f64(sum_im)); s.len()]
        }
        (true, false) => type3_1d_centered(axis0, &c_shifted, cfg_1d)?,
        (false, true) => type3_1d_centered(axis1, &c_shifted, cfg_1d)?,
        (true, true) => type3_2d_centered(axis0, axis1, &c_shifted, cfg_2d)?,
    };

    // Post-phase-shift by exp(i * σ * (s[k] * x0 + t[k] * y0)).
    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0;
        let z = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(F::from_f64(z.re), F::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot 3D Type-3 NUFFT (non-uniform `(x, y, z)` to arbitrary target frequencies `(s, t, u)`).
///
/// Computes:
///
/// ```text
/// f[k] = sum_{j=0}^{M-1} strengths[j] * exp(i * σ * (s[k] * x[j] + t[k] * y[j] + u[k] * z[j]))
/// ```
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if source slices or target slices have mismatched lengths.
/// - [`FftError::InvalidParameter`] if `tol` is outside `(0, 1)` or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
#[allow(clippy::too_many_arguments)]
pub fn nufft3d3<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    u: &[F],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<F>>, FftError> {
    nufft3d3_with_options(
        x,
        y,
        z,
        strengths,
        s,
        t,
        u,
        direction,
        NufftOptions::new(tol),
    )
}

/// One-shot 3D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// See [`nufft3d3`] for the mathematical definition.
///
/// # Errors
///
/// - [`FftError::LengthMismatch`] if source slices or target slices have mismatched lengths.
/// - [`FftError::InvalidParameter`] if `options` is invalid or any coordinate/frequency is non-finite.
/// - [`FftError::SizeOverflow`] if the intermediate grid overflows `usize`.
#[allow(clippy::too_many_arguments)]
pub fn nufft3d3_with_options<F: Float>(
    x: &[F],
    y: &[F],
    z: &[F],
    strengths: &[Complex<F>],
    s: &[F],
    t: &[F],
    u: &[F],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<F>>, FftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }

    if x.len() != z.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        });
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        });
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        });
    }

    if s.len() != u.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: u.len(),
        });
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(z, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;
    validate_finite(u, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(F::ZERO, F::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;
    let span2 = AxisSpan::from_slices(z, u)?;

    // Pre-phase-shift sources by exp(i * σ * (s0 * x' + t0 * y' + u0 * z')).
    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0)
            + span1.s0 * (y[j].to_f64() - span1.x0)
            + span2.s0 * (z[j].to_f64() - span2.x0);
        let val = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(F::from_f64(val.re), F::from_f64(val.im)));
    }

    let axis0 = Type3Axis { x, span: &span0, s };
    let axis1 = Type3Axis {
        x: y,
        span: &span1,
        s: t,
    };
    let axis2 = Type3Axis {
        x: z,
        span: &span2,
        s: u,
    };
    let cfg_1d = Type3StageCfg {
        direction,
        options,
        stage_tol_divisor: 2.0,
    };
    let cfg_2d = Type3StageCfg {
        direction,
        options,
        stage_tol_divisor: 4.0,
    };

    let mut out = match (span0.is_active(), span1.is_active(), span2.is_active()) {
        (false, false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &val in &c_shifted {
                sum_re += val.re.to_f64();
                sum_im += val.im.to_f64();
            }
            vec![Complex::new(F::from_f64(sum_re), F::from_f64(sum_im)); s.len()]
        }
        (true, false, false) => type3_1d_centered(axis0, &c_shifted, cfg_1d)?,
        (false, true, false) => type3_1d_centered(axis1, &c_shifted, cfg_1d)?,
        (false, false, true) => type3_1d_centered(axis2, &c_shifted, cfg_1d)?,
        (true, true, false) => type3_2d_centered(axis0, axis1, &c_shifted, cfg_2d)?,
        (true, false, true) => type3_2d_centered(axis0, axis2, &c_shifted, cfg_2d)?,
        (false, true, true) => type3_2d_centered(axis1, axis2, &c_shifted, cfg_2d)?,
        (true, true, true) => {
            let spread_tol = (options.tol / 6.0).max(f64::MIN_POSITIVE);
            let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
            let plan_opts = NufftOptions {
                tol: plan_tol,
                oversample: options.oversample,
            };

            let (w, beta) = choose_es_params(spread_tol, options.oversample);
            let half_w = 0.5 * (w as f64);
            let inv_half_w = 2.0 / (w as f64);

            let sc0 = Type3AxisScaling::build(&span0, w, options.oversample)?;
            let sc1 = Type3AxisScaling::build(&span1, w, options.oversample)?;
            let sc2 = Type3AxisScaling::build(&span2, w, options.oversample)?;
            let plane_stride = sc1
                .n_mid
                .checked_mul(sc2.n_mid)
                .ok_or(FftError::SizeOverflow)?;
            let total_mid = sc0
                .n_mid
                .checked_mul(plane_stride)
                .ok_or(FftError::SizeOverflow)?;

            let mut g = vec![Complex::new(F::ZERO, F::ZERO); total_mid];
            let mut w0 = [F::ZERO; MAX_ES_WIDTH];
            let mut w1 = [F::ZERO; MAX_ES_WIDTH];
            let mut w2 = [F::ZERO; MAX_ES_WIDTH];

            for j in 0..x.len() {
                let u0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
                let u1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;
                let u2 = (z[j].to_f64() - span2.x0) * sc2.x_to_grid + sc2.center;

                let start0 =
                    (Float::ceil(u0 - half_w) as isize).clamp(0, (sc0.n_mid - w) as isize) as usize;
                let start1 =
                    (Float::ceil(u1 - half_w) as isize).clamp(0, (sc1.n_mid - w) as isize) as usize;
                let start2 =
                    (Float::ceil(u2 - half_w) as isize).clamp(0, (sc2.n_mid - w) as isize) as usize;

                eval_es_weights((start0 as f64) - u0, inv_half_w, beta, w, &mut w0);
                eval_es_weights((start1 as f64) - u1, inv_half_w, beta, w, &mut w1);
                eval_es_weights((start2 as f64) - u2, inv_half_w, beta, w, &mut w2);

                let cj = c_shifted[j];

                for (m0, &wt0) in w0[..w].iter().enumerate() {
                    let c0 = Complex::new(cj.re * wt0, cj.im * wt0);
                    let plane_base = (start0 + m0) * plane_stride;

                    for (m1, &wt1) in w1[..w].iter().enumerate() {
                        let c01 = Complex::new(c0.re * wt1, c0.im * wt1);
                        let row_base = plane_base + (start1 + m1) * sc2.n_mid + start2;
                        spread_complex_row(&mut g[row_base..row_base + w], c01, &w2[..w]);
                    }
                }
            }

            let plan2 = NufftPlan3D::<F>::new(sc0.n_mid, sc1.n_mid, sc2.n_mid, plan_opts)?;
            let mut y0_targets = Vec::with_capacity(s.len());
            let mut y1_targets = Vec::with_capacity(t.len());
            let mut y2_targets = Vec::with_capacity(u.len());

            for k in 0..s.len() {
                y0_targets.push(F::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target));
                y1_targets.push(F::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target));
                y2_targets.push(F::from_f64((u[k].to_f64() - span2.s0) * sc2.s_to_target));
            }

            let mut res = plan2.type2(&y0_targets, &y1_targets, &y2_targets, &g, direction)?;
            let quad = EsFourierQuad::new(beta);
            let deconv0 =
                EsDeconvCheb::build(&quad, half_w, half_w * span0.half_s * sc0.s_to_target);
            let deconv1 =
                EsDeconvCheb::build(&quad, half_w, half_w * span1.half_s * sc1.s_to_target);
            let deconv2 =
                EsDeconvCheb::build(&quad, half_w, half_w * span2.half_s * sc2.s_to_target);

            for k in 0..s.len() {
                let y0_k = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
                let y1_k = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
                let y2_k = (u[k].to_f64() - span2.s0) * sc2.s_to_target;
                let deconv = deconv0.eval_deconv(half_w * y0_k)
                    * deconv1.eval_deconv(half_w * y1_k)
                    * deconv2.eval_deconv(half_w * y2_k);

                res[k] = Complex::new(
                    F::from_f64(res[k].re.to_f64() * deconv),
                    F::from_f64(res[k].im.to_f64() * deconv),
                );
            }

            res
        }
    };

    // Post-phase-shift by exp(i * σ * (s[k] * x0 + t[k] * y0 + u[k] * z0)).
    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0 + u[k].to_f64() * span2.x0;
        let val = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(F::from_f64(val.re), F::from_f64(val.im));
    }

    Ok(out)
}
