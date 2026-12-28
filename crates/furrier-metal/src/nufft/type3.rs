//! GPU Type-3 NUFFT (Lee–Greengard recentered single-command-buffer spread + Type-2).

use std::f64::consts::{PI, TAU};

use broomstick_complex::Complex;
use furrier_core::{Direction, FftError, NufftOptions};

use crate::MetalFftError;
use crate::graph::{GraphBuffer, MetalFftGraph};
use crate::plan1d::{ParamBox, PassBufferBinding, to_u32};
use crate::scalar::{MetalKernelsExt, MetalScalar};
use crate::workspace::MetalWorkspace;

use super::common::{
    BASE_BIN_1D, BASE_BIN_2D, BASE_BIN_3D, EsFourierQuad, alloc_complex_buffer, alloc_u32_buffer,
    choose_bin_grid, choose_es_params, cis_f64, fold_to_grid_scalar, make_nufft_params,
    sort_points_1d, sort_points_2d, sort_points_3d, validate_finite, validate_options,
};
use super::plan1d::MetalNufftPlan1D;
use super::plan2d::MetalNufftPlan2D;
use super::plan3d::MetalNufftPlan3D;

struct AxisSpan {
    x0: f64,
    half_x: f64,
    s0: f64,
    half_s: f64,
}

impl AxisSpan {
    fn from_slices<S: MetalScalar>(x: &[S], s: &[S]) -> Result<Self, FftError> {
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

        let x0 = f64::midpoint(x_min, x_max);
        let half_x = 0.5 * (x_max - x_min);
        let s0 = f64::midpoint(s_min, s_max);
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

struct Type3AxisScaling {
    n_mid: usize,
    center: f64,
    x_to_grid: f64,
    s_to_target: f64,
}

impl Type3AxisScaling {
    fn build(span: &AxisSpan, w: usize, oversample: f64) -> Result<Self, MetalFftError> {
        let half_w = 0.5 * (w as f64);
        let space_bandwidth = span.half_x * span.half_s;
        let min_half = (oversample / PI) * space_bandwidth + half_w + 2.0;

        if !min_half.is_finite() || min_half > ((usize::MAX / 8) as f64) {
            return Err(FftError::SizeOverflow.into());
        }

        let half_n_mid = (min_half.ceil() as usize).max(w + 2);
        let n_mid = half_n_mid.checked_mul(2).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(n_mid)?;

        let half_grid = (half_n_mid as f64) - half_w - 2.0;
        let gamma = ((n_mid as f64) / (2.0 * (PI * oversample * half_grid).sqrt()))
            * (span.half_x.sqrt() / span.half_s.sqrt());

        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "NUFFT Type-3 rescaling parameter underflowed or overflowed".into(),
            }
            .into());
        }

        Ok(Self {
            n_mid,
            center: half_n_mid as f64,
            x_to_grid: (n_mid as f64) / (TAU * gamma),
            s_to_target: (TAU * gamma) / (n_mid as f64),
        })
    }
}

fn type3_1d_centered_gpu<S: MetalScalar>(
    x: &[S],
    span: &AxisSpan,
    c_shifted: &[Complex<S>],
    s: &[S],
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    let stage_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let stage_opts = NufftOptions::new(stage_tol).with_oversample(options.oversample);

    let (w, beta) = choose_es_params(stage_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let sc = Type3AxisScaling::build(span, w, options.oversample)?;
    let (bin_size, num_bins) = choose_bin_grid(sc.n_mid, w, BASE_BIN_1D);

    let plan2 = MetalNufftPlan1D::<S>::new(sc.n_mid, stage_opts)?;
    let ctx = plan2.ctx;
    let kernels = plan2.kernels;

    let mut u_src = Vec::with_capacity(x.len());
    let mut bins = Vec::with_capacity(x.len());

    for &xj in x {
        let u = (xj.to_f64() - span.x0) * sc.x_to_grid + sc.center;
        let cell = (u.floor() as isize).clamp(0, (sc.n_mid - 1) as isize) as usize;
        u_src.push(S::from_f64(u));
        bins.push((cell / bin_size).min(num_bins - 1));
    }

    let (u_sorted, c_sorted, offsets) = sort_points_1d(&u_src, c_shifted, &bins, num_bins);
    let u_src_buf = S::alloc_real_table(ctx, &u_sorted)?;
    let c_src_buf = alloc_complex_buffer(ctx, &c_sorted)?;
    let off_buf = alloc_u32_buffer(ctx, &offsets)?;

    let inv_h2 = (plan2.grid_len as f64) / TAU;
    let u_tgt: Vec<S> = s
        .iter()
        .map(|&sk| {
            let y_k = S::from_f64((sk.to_f64() - span.s0) * sc.s_to_target);
            fold_to_grid_scalar(y_k, plan2.grid_len, inv_h2).0
        })
        .collect();
    let u_tgt_buf = S::alloc_real_table(ctx, &u_tgt)?;

    let out_bytes = s
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let out_buf = ctx.alloc_shared_bytes(out_bytes)?;

    let g_bytes = sc
        .n_mid
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let spread_params = make_nufft_params::<S>(
        [sc.n_mid, 1, 1],
        [sc.n_mid, 1, 1],
        [num_bins, 1, 1],
        [bin_size, 1, 1],
        x.len(),
        w,
        beta,
    )?;

    let mut graph = MetalFftGraph::with_context(ctx);
    let g_buf = graph.alloc_transient(g_bytes)?;

    graph.recorder_mut().push_1d(
        S::pipe_nufft_spread_1d(kernels),
        &[
            PassBufferBinding::new(0, &u_src_buf),
            PassBufferBinding::new(1, &c_src_buf),
            PassBufferBinding::new(2, &off_buf),
            PassBufferBinding::new(3, g_buf),
        ],
        4,
        ParamBox::Nufft(spread_params),
        sc.n_mid,
    );

    plan2.encode_type2_from_buf(
        &u_tgt_buf,
        GraphBuffer::Transient(g_buf),
        &out_buf,
        s.len(),
        direction,
        &mut graph,
    )?;

    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: All buffers are exclusively owned for this call.
    unsafe { graph.execute_with_workspace(&mut ws)? };

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::download_complex(&out_buf, &mut out);

    let quad = EsFourierQuad::new(beta);
    for (dst, &sk) in out.iter_mut().zip(s.iter()) {
        let y_k = (sk.to_f64() - span.s0) * sc.s_to_target;
        let deconv = 1.0 / (half_w * quad.eval(half_w * y_k));
        *dst = Complex::new(
            S::from_f64(dst.re.to_f64() * deconv),
            S::from_f64(dst.im.to_f64() * deconv),
        );
    }

    Ok(out)
}

fn type3_2d_centered_gpu<S: MetalScalar>(
    src: [&[S]; 2],
    spans: [&AxisSpan; 2],
    c_shifted: &[Complex<S>],
    tgt: [&[S]; 2],
    direction: Direction,
    options: NufftOptions,
    stage_tol_divisor: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    let [x, y] = src;
    let [span0, span1] = spans;
    let [s, t] = tgt;
    let spread_tol = (options.tol / stage_tol_divisor).max(f64::MIN_POSITIVE);
    let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let plan_opts = NufftOptions::new(plan_tol).with_oversample(options.oversample);

    let (w, beta) = choose_es_params(spread_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let sc0 = Type3AxisScaling::build(span0, w, options.oversample)?;
    let sc1 = Type3AxisScaling::build(span1, w, options.oversample)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total_mid)?;

    let (bs0, nb0) = choose_bin_grid(sc0.n_mid, w, BASE_BIN_2D);
    let (bs1, nb1) = choose_bin_grid(sc1.n_mid, w, BASE_BIN_2D);

    let plan2 = MetalNufftPlan2D::<S>::new(sc0.n_mid, sc1.n_mid, plan_opts)?;
    let ctx = plan2.ctx;
    let kernels = plan2.kernels;

    let mut u0 = Vec::with_capacity(x.len());
    let mut u1 = Vec::with_capacity(x.len());
    let mut bins = Vec::with_capacity(x.len());

    for j in 0..x.len() {
        let v0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
        let v1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;
        let c0 = (v0.floor() as isize).clamp(0, (sc0.n_mid - 1) as isize) as usize;
        let c1 = (v1.floor() as isize).clamp(0, (sc1.n_mid - 1) as isize) as usize;
        let b0 = (c0 / bs0).min(nb0 - 1);
        let b1 = (c1 / bs1).min(nb1 - 1);

        u0.push(S::from_f64(v0));
        u1.push(S::from_f64(v1));
        bins.push(b0 * nb1 + b1);
    }

    let (u0_s, u1_s, c_s, offsets) = sort_points_2d(&u0, &u1, c_shifted, &bins, nb0 * nb1);
    let u0_src_buf = S::alloc_real_table(ctx, &u0_s)?;
    let u1_src_buf = S::alloc_real_table(ctx, &u1_s)?;
    let c_src_buf = alloc_complex_buffer(ctx, &c_s)?;
    let off_buf = alloc_u32_buffer(ctx, &offsets)?;

    let inv_h0 = (plan2.nf0 as f64) / TAU;
    let inv_h1 = (plan2.nf1 as f64) / TAU;
    let mut u0_tgt = Vec::with_capacity(s.len());
    let mut u1_tgt = Vec::with_capacity(s.len());

    for k in 0..s.len() {
        let y0 = S::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target);
        let y1 = S::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target);
        u0_tgt.push(fold_to_grid_scalar(y0, plan2.nf0, inv_h0).0);
        u1_tgt.push(fold_to_grid_scalar(y1, plan2.nf1, inv_h1).0);
    }

    let u0_tgt_buf = S::alloc_real_table(ctx, &u0_tgt)?;
    let u1_tgt_buf = S::alloc_real_table(ctx, &u1_tgt)?;
    let out_bytes = s
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let out_buf = ctx.alloc_shared_bytes(out_bytes)?;

    let g_bytes = total_mid
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let spread_params = make_nufft_params::<S>(
        [sc0.n_mid, sc1.n_mid, 1],
        [sc0.n_mid, sc1.n_mid, 1],
        [nb0, nb1, 1],
        [bs0, bs1, 1],
        x.len(),
        w,
        beta,
    )?;

    let mut graph = MetalFftGraph::with_context(ctx);
    let g_buf = graph.alloc_transient(g_bytes)?;

    graph.recorder_mut().push_1d(
        S::pipe_nufft_spread_2d(kernels),
        &[
            PassBufferBinding::new(0, &u0_src_buf),
            PassBufferBinding::new(1, &u1_src_buf),
            PassBufferBinding::new(2, &c_src_buf),
            PassBufferBinding::new(3, &off_buf),
            PassBufferBinding::new(4, g_buf),
        ],
        5,
        ParamBox::Nufft(spread_params),
        total_mid,
    );

    plan2.encode_type2_from_buf(
        [&u0_tgt_buf, &u1_tgt_buf],
        GraphBuffer::Transient(g_buf),
        &out_buf,
        s.len(),
        direction,
        &mut graph,
    )?;

    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: All buffers are exclusively owned for this call.
    unsafe { graph.execute_with_workspace(&mut ws)? };

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::download_complex(&out_buf, &mut out);

    let quad = EsFourierQuad::new(beta);
    for k in 0..s.len() {
        let y0 = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
        let y1 = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
        let deconv = 1.0 / ((half_w * quad.eval(half_w * y0)) * (half_w * quad.eval(half_w * y1)));
        out[k] = Complex::new(
            S::from_f64(out[k].re.to_f64() * deconv),
            S::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

fn type3_3d_centered_gpu<S: MetalScalar>(
    src: [&[S]; 3],
    spans: [&AxisSpan; 3],
    c_shifted: &[Complex<S>],
    tgt: [&[S]; 3],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    let [x, y, z] = src;
    let [span0, span1, span2] = spans;
    let [s, t, u] = tgt;
    let spread_tol = (options.tol / 6.0).max(f64::MIN_POSITIVE);
    let plan_tol = (options.tol * 0.5).max(f64::MIN_POSITIVE);
    let plan_opts = NufftOptions::new(plan_tol).with_oversample(options.oversample);

    let (w, beta) = choose_es_params(spread_tol, options.oversample);
    let half_w = 0.5 * (w as f64);
    let sc0 = Type3AxisScaling::build(span0, w, options.oversample)?;
    let sc1 = Type3AxisScaling::build(span1, w, options.oversample)?;
    let sc2 = Type3AxisScaling::build(span2, w, options.oversample)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .and_then(|v| v.checked_mul(sc2.n_mid))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total_mid)?;

    let (bs0, nb0) = choose_bin_grid(sc0.n_mid, w, BASE_BIN_3D);
    let (bs1, nb1) = choose_bin_grid(sc1.n_mid, w, BASE_BIN_3D);
    let (bs2, nb2) = choose_bin_grid(sc2.n_mid, w, BASE_BIN_3D);

    let plan2 = MetalNufftPlan3D::<S>::new(sc0.n_mid, sc1.n_mid, sc2.n_mid, plan_opts)?;
    let ctx = plan2.ctx;
    let kernels = plan2.kernels;

    let mut u0 = Vec::with_capacity(x.len());
    let mut u1 = Vec::with_capacity(x.len());
    let mut u2 = Vec::with_capacity(x.len());
    let mut bins = Vec::with_capacity(x.len());

    for j in 0..x.len() {
        let v0 = (x[j].to_f64() - span0.x0) * sc0.x_to_grid + sc0.center;
        let v1 = (y[j].to_f64() - span1.x0) * sc1.x_to_grid + sc1.center;
        let v2 = (z[j].to_f64() - span2.x0) * sc2.x_to_grid + sc2.center;
        let c0 = (v0.floor() as isize).clamp(0, (sc0.n_mid - 1) as isize) as usize;
        let c1 = (v1.floor() as isize).clamp(0, (sc1.n_mid - 1) as isize) as usize;
        let c2 = (v2.floor() as isize).clamp(0, (sc2.n_mid - 1) as isize) as usize;
        let b0 = (c0 / bs0).min(nb0 - 1);
        let b1 = (c1 / bs1).min(nb1 - 1);
        let b2 = (c2 / bs2).min(nb2 - 1);

        u0.push(S::from_f64(v0));
        u1.push(S::from_f64(v1));
        u2.push(S::from_f64(v2));
        bins.push((b0 * nb1 + b1) * nb2 + b2);
    }

    let (u0_s, u1_s, u2_s, c_s, offsets) =
        sort_points_3d(&u0, &u1, &u2, c_shifted, &bins, nb0 * nb1 * nb2);
    let u0_src_buf = S::alloc_real_table(ctx, &u0_s)?;
    let u1_src_buf = S::alloc_real_table(ctx, &u1_s)?;
    let u2_src_buf = S::alloc_real_table(ctx, &u2_s)?;
    let c_src_buf = alloc_complex_buffer(ctx, &c_s)?;
    let off_buf = alloc_u32_buffer(ctx, &offsets)?;

    let inv_h0 = (plan2.nf0 as f64) / TAU;
    let inv_h1 = (plan2.nf1 as f64) / TAU;
    let inv_h2 = (plan2.nf2 as f64) / TAU;
    let mut u0_tgt = Vec::with_capacity(s.len());
    let mut u1_tgt = Vec::with_capacity(s.len());
    let mut u2_tgt = Vec::with_capacity(s.len());

    for k in 0..s.len() {
        let y0 = S::from_f64((s[k].to_f64() - span0.s0) * sc0.s_to_target);
        let y1 = S::from_f64((t[k].to_f64() - span1.s0) * sc1.s_to_target);
        let y2 = S::from_f64((u[k].to_f64() - span2.s0) * sc2.s_to_target);
        u0_tgt.push(fold_to_grid_scalar(y0, plan2.nf0, inv_h0).0);
        u1_tgt.push(fold_to_grid_scalar(y1, plan2.nf1, inv_h1).0);
        u2_tgt.push(fold_to_grid_scalar(y2, plan2.nf2, inv_h2).0);
    }

    let u0_tgt_buf = S::alloc_real_table(ctx, &u0_tgt)?;
    let u1_tgt_buf = S::alloc_real_table(ctx, &u1_tgt)?;
    let u2_tgt_buf = S::alloc_real_table(ctx, &u2_tgt)?;
    let out_bytes = s
        .len()
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let out_buf = ctx.alloc_shared_bytes(out_bytes)?;

    let g_bytes = total_mid
        .checked_mul(S::COMPLEX_BYTES)
        .ok_or(FftError::SizeOverflow)?;
    let spread_params = make_nufft_params::<S>(
        [sc0.n_mid, sc1.n_mid, sc2.n_mid],
        [sc0.n_mid, sc1.n_mid, sc2.n_mid],
        [nb0, nb1, nb2],
        [bs0, bs1, bs2],
        x.len(),
        w,
        beta,
    )?;

    let mut graph = MetalFftGraph::with_context(ctx);
    let g_buf = graph.alloc_transient(g_bytes)?;

    graph.recorder_mut().push_1d(
        S::pipe_nufft_spread_3d(kernels),
        &[
            PassBufferBinding::new(0, &u0_src_buf),
            PassBufferBinding::new(1, &u1_src_buf),
            PassBufferBinding::new(2, &u2_src_buf),
            PassBufferBinding::new(3, &c_src_buf),
            PassBufferBinding::new(4, &off_buf),
            PassBufferBinding::new(5, g_buf),
        ],
        6,
        ParamBox::Nufft(spread_params),
        total_mid,
    );

    plan2.encode_type2_from_buf(
        [&u0_tgt_buf, &u1_tgt_buf, &u2_tgt_buf],
        GraphBuffer::Transient(g_buf),
        &out_buf,
        s.len(),
        direction,
        &mut graph,
    )?;

    let mut ws = MetalWorkspace::with_context(ctx);
    // SAFETY: All buffers are exclusively owned for this call.
    unsafe { graph.execute_with_workspace(&mut ws)? };

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::download_complex(&out_buf, &mut out);

    let quad = EsFourierQuad::new(beta);
    for k in 0..s.len() {
        let y0 = (s[k].to_f64() - span0.s0) * sc0.s_to_target;
        let y1 = (t[k].to_f64() - span1.s0) * sc1.s_to_target;
        let y2 = (u[k].to_f64() - span2.s0) * sc2.s_to_target;
        let deconv = 1.0
            / ((half_w * quad.eval(half_w * y0))
                * (half_w * quad.eval(half_w * y1))
                * (half_w * quad.eval(half_w * y2)));
        out[k] = Complex::new(
            S::from_f64(out[k].re.to_f64() * deconv),
            S::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// One-shot Apple Silicon Metal GPU 1D Type-3 NUFFT (non-uniform source points `x` to arbitrary
/// non-uniform target frequencies `targets`).
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on mismatched lengths, invalid `tol`, non-finite coordinates,
/// or grid overflow, [`MetalFftError::ExceedsGpuLimit`] if derived grid sizes exceed `u32::MAX`,
/// or [`MetalFftError::Metal`] if Metal device initialization or execution fails.
pub fn metal_nufft1d3<S: MetalScalar>(
    x: &[S],
    strengths: &[Complex<S>],
    targets: &[S],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    metal_nufft1d3_with_options(x, strengths, targets, direction, NufftOptions::new(tol))
}

/// One-shot Apple Silicon Metal GPU 1D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// # Errors
///
/// See [`metal_nufft1d3`].
pub fn metal_nufft1d3_with_options<S: MetalScalar>(
    x: &[S],
    strengths: &[Complex<S>],
    targets: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    validate_options(options)?;

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(targets, "NUFFT target frequencies must be finite")?;

    if targets.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(S::ZERO, S::ZERO); targets.len()]);
    }

    let span = AxisSpan::from_slices(x, targets)?;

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
            out.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
        }

        return Ok(out);
    }

    let mut c_shifted = Vec::with_capacity(x.len());
    for (&xj, &cj) in x.iter().zip(strengths.iter()) {
        let phase = cis_f64(span.s0 * (xj.to_f64() - span.x0), direction);
        let z = Complex::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
        c_shifted.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
    }

    let mut out = type3_1d_centered_gpu(x, &span, &c_shifted, targets, direction, options, 2.0)?;

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let post = cis_f64(sk.to_f64() * span.x0, direction);
        let z = Complex::new(dst.re.to_f64(), dst.im.to_f64()) * post;
        *dst = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot Apple Silicon Metal GPU 2D Type-3 NUFFT (non-uniform `(x, y)` to arbitrary target
/// frequencies `(s, t)`).
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on mismatched lengths, invalid `tol`, non-finite coordinates,
/// or grid overflow, [`MetalFftError::ExceedsGpuLimit`] if derived grid sizes exceed `u32::MAX`,
/// or [`MetalFftError::Metal`] if Metal device initialization or execution fails.
pub fn metal_nufft2d3<S: MetalScalar>(
    x: &[S],
    y: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    metal_nufft2d3_with_options(x, y, strengths, s, t, direction, NufftOptions::new(tol))
}

/// One-shot Apple Silicon Metal GPU 2D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// # Errors
///
/// See [`metal_nufft2d3`].
pub fn metal_nufft2d3_with_options<S: MetalScalar>(
    x: &[S],
    y: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        }
        .into());
    }

    validate_finite(x, "NUFFT source coordinates must be finite")?;
    validate_finite(y, "NUFFT source coordinates must be finite")?;
    validate_finite(s, "NUFFT target frequencies must be finite")?;
    validate_finite(t, "NUFFT target frequencies must be finite")?;

    if s.is_empty() {
        return Ok(Vec::new());
    }

    if x.is_empty() {
        return Ok(vec![Complex::new(S::ZERO, S::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;

    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0) + span1.s0 * (y[j].to_f64() - span1.x0);
        let z = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active()) {
        (false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &z in &c_shifted {
                sum_re += z.re.to_f64();
                sum_im += z.im.to_f64();
            }
            vec![Complex::new(S::from_f64(sum_re), S::from_f64(sum_im)); s.len()]
        }
        (true, false) => type3_1d_centered_gpu(x, &span0, &c_shifted, s, direction, options, 2.0)?,
        (false, true) => type3_1d_centered_gpu(y, &span1, &c_shifted, t, direction, options, 2.0)?,
        (true, true) => type3_2d_centered_gpu(
            [x, y],
            [&span0, &span1],
            &c_shifted,
            [s, t],
            direction,
            options,
            4.0,
        )?,
    };

    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0;
        let z = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot Apple Silicon Metal GPU 3D Type-3 NUFFT (non-uniform `(x, y, z)` to arbitrary target
/// frequencies `(s, t, u)`).
///
/// # Errors
///
/// Returns [`MetalFftError::Fft`] on mismatched lengths, invalid `tol`, non-finite coordinates,
/// or grid overflow, [`MetalFftError::ExceedsGpuLimit`] if derived grid sizes exceed `u32::MAX`,
/// or [`MetalFftError::Metal`] if Metal device initialization or execution fails.
#[allow(clippy::too_many_arguments)]
pub fn metal_nufft3d3<S: MetalScalar>(
    x: &[S],
    y: &[S],
    z: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    u: &[S],
    direction: Direction,
    tol: f64,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    metal_nufft3d3_with_options(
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

/// One-shot Apple Silicon Metal GPU 3D Type-3 NUFFT with explicit [`NufftOptions`].
///
/// # Errors
///
/// See [`metal_nufft3d3`].
#[allow(clippy::too_many_arguments)]
pub fn metal_nufft3d3_with_options<S: MetalScalar>(
    x: &[S],
    y: &[S],
    z: &[S],
    strengths: &[Complex<S>],
    s: &[S],
    t: &[S],
    u: &[S],
    direction: Direction,
    options: NufftOptions,
) -> Result<Vec<Complex<S>>, MetalFftError> {
    validate_options(options)?;

    if x.len() != y.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != z.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(FftError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if s.len() != t.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        }
        .into());
    }

    if s.len() != u.len() {
        return Err(FftError::LengthMismatch {
            expected: s.len(),
            actual: u.len(),
        }
        .into());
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
        return Ok(vec![Complex::new(S::ZERO, S::ZERO); s.len()]);
    }

    let span0 = AxisSpan::from_slices(x, s)?;
    let span1 = AxisSpan::from_slices(y, t)?;
    let span2 = AxisSpan::from_slices(z, u)?;

    let mut c_shifted = Vec::with_capacity(x.len());
    for j in 0..x.len() {
        let angle = span0.s0 * (x[j].to_f64() - span0.x0)
            + span1.s0 * (y[j].to_f64() - span1.x0)
            + span2.s0 * (z[j].to_f64() - span2.x0);
        let val = Complex::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_f64(angle, direction);
        c_shifted.push(Complex::new(S::from_f64(val.re), S::from_f64(val.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active(), span2.is_active()) {
        (false, false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &val in &c_shifted {
                sum_re += val.re.to_f64();
                sum_im += val.im.to_f64();
            }
            vec![Complex::new(S::from_f64(sum_re), S::from_f64(sum_im)); s.len()]
        }
        (true, false, false) => {
            type3_1d_centered_gpu(x, &span0, &c_shifted, s, direction, options, 2.0)?
        }
        (false, true, false) => {
            type3_1d_centered_gpu(y, &span1, &c_shifted, t, direction, options, 2.0)?
        }
        (false, false, true) => {
            type3_1d_centered_gpu(z, &span2, &c_shifted, u, direction, options, 2.0)?
        }
        (true, true, false) => type3_2d_centered_gpu(
            [x, y],
            [&span0, &span1],
            &c_shifted,
            [s, t],
            direction,
            options,
            4.0,
        )?,
        (true, false, true) => type3_2d_centered_gpu(
            [x, z],
            [&span0, &span2],
            &c_shifted,
            [s, u],
            direction,
            options,
            4.0,
        )?,
        (false, true, true) => type3_2d_centered_gpu(
            [y, z],
            [&span1, &span2],
            &c_shifted,
            [t, u],
            direction,
            options,
            4.0,
        )?,
        (true, true, true) => type3_3d_centered_gpu(
            [x, y, z],
            [&span0, &span1, &span2],
            &c_shifted,
            [s, t, u],
            direction,
            options,
        )?,
    };

    for k in 0..s.len() {
        let angle = s[k].to_f64() * span0.x0 + t[k].to_f64() * span1.x0 + u[k].to_f64() * span2.x0;
        let val = Complex::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_f64(angle, direction);
        out[k] = Complex::new(S::from_f64(val.re), S::from_f64(val.im));
    }

    Ok(out)
}
