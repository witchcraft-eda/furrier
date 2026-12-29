//! AMD HIP GPU Type-3 NUFFT (non-uniform source points to arbitrary non-uniform target
//! frequencies) in 1D, 2D, and 3D using Lee–Greengard recentering + single-flight GPU ES
//! spreading + [`HipNufftPlan1D`] / [`HipNufftPlan2D`] / [`HipNufftPlan3D`] Type-2 evaluation.

#![deny(unsafe_op_in_unsafe_fn)]

use std::f64::consts::{PI, TAU};

use broomstick_complex::{Complex, Complex64};
use cauldrun_hip::{HipContext, HipError};
use furrier_core::FftError;
use furrier_spectral::SpectralError;

use crate::HipFftError;
use crate::graph::DispatchTarget;
use crate::kernels::{
    GpuPrecision, NufftDeconvParams, NufftInterp1dParams, NufftInterp2dParams, NufftInterp3dParams,
    PrecisionKernels, encode_zero_bytes,
};
use crate::plan1d::{SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::{HipFftPrecision, HipScalar};
use crate::workspace::HipWorkspace;

use super::plan1d::HipNufftPlan1D;
use super::plan2d::HipNufftPlan2D;
use super::plan3d::HipNufftPlan3D;
use super::{NufftBuf, es_hat_phi_angle, es_kernel_params};

#[inline]
fn cis_sign(angle: f64, sign: i32) -> Complex64 {
    let (s, c) = angle.sin_cos();
    if sign > 0 {
        Complex64::new(c, s)
    } else {
        Complex64::new(c, -s)
    }
}

fn validate_finite_f64(slice: &[f64], msg: &str) -> Result<(), HipFftError> {
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(SpectralError::InvalidParameter {
            message: msg.into(),
        }
        .into());
    }

    Ok(())
}

fn validate_sign(sign: i32) -> Result<(), HipFftError> {
    if sign != 1 && sign != -1 {
        return Err(SpectralError::InvalidParameter {
            message: "NUFFT sign must be +1 or -1".into(),
        }
        .into());
    }

    Ok(())
}

struct AxisSpan {
    x0: f64,
    half_x: f64,
    s0: f64,
    half_s: f64,
}

impl AxisSpan {
    fn from_slices(x: &[f64], s: &[f64]) -> Result<Self, HipFftError> {
        let mut x_min = x[0];
        let mut x_max = x_min;

        for &xj in &x[1..] {
            x_min = x_min.min(xj);
            x_max = x_max.max(xj);
        }

        let mut s_min = s[0];
        let mut s_max = s_min;

        for &sk in &s[1..] {
            s_min = s_min.min(sk);
            s_max = s_max.max(sk);
        }

        let x0 = f64::midpoint(x_min, x_max);
        let half_x = 0.5 * (x_max - x_min);
        let s0 = f64::midpoint(s_min, s_max);
        let half_s = 0.5 * (s_max - s_min);

        if !x0.is_finite() || !half_x.is_finite() || !s0.is_finite() || !half_s.is_finite() {
            return Err(SpectralError::InvalidParameter {
                message: "NUFFT Type-3 coordinate spans overflow finite f64 range".into(),
            }
            .into());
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
    inv_gamma: f64,
    s_to_target: f64,
}

impl Type3AxisScaling {
    fn build(span: &AxisSpan, width: usize) -> Result<Self, HipFftError> {
        const OVERSAMPLE: f64 = 2.0;

        let half_w = 0.5 * (width as f64);
        let space_bandwidth = span.half_x * span.half_s;
        let min_half = (OVERSAMPLE / PI) * space_bandwidth + half_w + 2.0;

        if !min_half.is_finite() || min_half > ((usize::MAX / 8) as f64) {
            return Err(FftError::SizeOverflow.into());
        }

        let half_n_mid = (min_half.ceil() as usize).max(width + 2);
        let n_mid = half_n_mid.checked_mul(2).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(n_mid)?;

        let half_grid = (half_n_mid as f64) - half_w - 2.0;
        let gamma = ((n_mid as f64) / (2.0 * (PI * OVERSAMPLE * half_grid).sqrt()))
            * (span.half_x.sqrt() / span.half_s.sqrt());

        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(SpectralError::InvalidParameter {
                message: "NUFFT Type-3 rescaling parameter underflowed or overflowed".into(),
            }
            .into());
        }

        Ok(Self {
            n_mid,
            inv_gamma: 1.0 / gamma,
            s_to_target: (TAU * gamma) / (n_mid as f64),
        })
    }
}

fn type3_1d_centered_hip<S: HipScalar>(
    ctx: &'static HipContext,
    x: &[f64],
    span: &AxisSpan,
    c_shifted: &[Complex<S>],
    s: &[f64],
    sign: i32,
    precision: HipFftPrecision,
) -> Result<Vec<Complex<S>>, HipFftError> {
    let prec = S::resolve_precision(ctx, precision);
    let (width, beta) = es_kernel_params(prec);
    let sc = Type3AxisScaling::build(span, width)?;

    let plan2 = HipNufftPlan1D::<S>::with_context_and_precision(ctx, sc.n_mid, sign, precision)?;
    let kernels = PrecisionKernels::for_precision(prec)?;

    let x_scaled: Vec<f64> = x
        .iter()
        .map(|&xj| (xj - span.x0) * sc.inv_gamma + PI)
        .collect();
    let y_tgt: Vec<f64> = s
        .iter()
        .map(|&sk| (sk - span.s0) * sc.s_to_target)
        .collect();

    let c_bytes = c_shifted
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let x_bytes = x_scaled
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(FftError::SizeOverflow)?;
    let y_bytes = y_tgt
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(FftError::SizeOverflow)?;

    let x_off = checked_align_up(c_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    let y_off = checked_align_up(
        x_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let dev_p_bytes = y_off.checked_add(y_bytes).ok_or(FftError::SizeOverflow)?;

    let out_bytes = s
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;

    let mid_bytes = sc
        .n_mid
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let mid_span = checked_align_up(mid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    let (grid_span, fft_scr, type2_scr) = plan2.checked_device_scratch_layout()?;
    let scr_bytes = mid_span
        .checked_add(type2_scr)
        .ok_or(FftError::SizeOverflow)?;

    let mut ws = HipWorkspace::with_context(ctx)?;
    let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
        ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
    let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
        message: "HIP NUFFT Type-3 scratch missing".into(),
    })?;

    S::pack_complex_pinned(prec, c_shifted, pin_in);
    // SAFETY: `x_off` and `y_off` are 256-byte aligned and in-bounds of `pin_in`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            x_scaled.as_ptr(),
            pin_in.as_mut_ptr().add(x_off).cast::<f64>(),
            x_scaled.len(),
        );
        std::ptr::copy_nonoverlapping(
            y_tgt.as_ptr(),
            pin_in.as_mut_ptr().add(y_off).cast::<f64>(),
            y_tgt.len(),
        );
    }

    let spread_params = NufftInterp1dParams {
        n_pts: to_u32(x.len())?,
        n_grid: to_u32(sc.n_mid)?,
        width: to_u32(width)?,
        _pad: 0,
        beta,
    };
    let ds_params = NufftDeconvParams {
        n_modes: to_u32(sc.n_mid)?,
        n_grid: to_u32(sc.n_mid)?,
        sign_pos: u32::from(sign > 0),
        _pad: 0,
    };
    let fft_scr_off = mid_span
        .checked_add(grid_span)
        .ok_or(FftError::SizeOverflow)?;
    let inner_fft_scr = (fft_scr > 0).then_some(&*scratch);

    flight.record_start()?;

    // SAFETY: Disjoint pooled buffers and sub-ranges stay live through `flight.synchronize()`.
    unsafe {
        flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
        let mut target = DispatchTarget::Flight(flight);

        encode_zero_bytes(&mut target, kernels, scratch, 0, mid_bytes)?;
        target.launch_1d(
            &kernels.nufft_spread_1d,
            &[(dev_p, x_off), (dev_p, 0), (scratch, 0)],
            &spread_params,
            x.len(),
        )?;

        if prec == GpuPrecision::DoubleSingle {
            target.launch_1d(
                &kernels.nufft_double2_to_ds,
                &[(scratch, 0)],
                &ds_params,
                sc.n_mid,
            )?;
        }

        plan2.encode_type2_target_with_offsets(
            &mut target,
            NufftBuf::zero(scratch),
            NufftBuf::at(dev_p, y_off),
            s.len(),
            NufftBuf::zero(dev_s),
            NufftBuf::at(scratch, mid_span),
            inner_fft_scr,
            fft_scr_off,
        )?;

        flight.download_async(dev_s, pin_out, out_bytes)?;
    }

    flight.record_end()?;
    flight.synchronize()?;

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::unpack_complex_pinned(prec, pin_out, &mut out);

    for (dst, &yk) in out.iter_mut().zip(y_tgt.iter()) {
        let deconv = 1.0 / es_hat_phi_angle(yk, width, beta);
        *dst = Complex::new(
            S::from_f64(dst.re.to_f64() * deconv),
            S::from_f64(dst.im.to_f64() * deconv),
        );
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn type3_2d_centered_hip<S: HipScalar>(
    ctx: &'static HipContext,
    src: [&[f64]; 2],
    spans: [&AxisSpan; 2],
    c_shifted: &[Complex<S>],
    tgt: [&[f64]; 2],
    sign: i32,
    precision: HipFftPrecision,
) -> Result<Vec<Complex<S>>, HipFftError> {
    let [x, y] = src;
    let [span0, span1] = spans;
    let [s, t] = tgt;

    let prec = S::resolve_precision(ctx, precision);
    let (width, beta) = es_kernel_params(prec);
    let sc0 = Type3AxisScaling::build(span0, width)?;
    let sc1 = Type3AxisScaling::build(span1, width)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total_mid)?;

    let plan2 = HipNufftPlan2D::<S>::with_context_and_precision(
        ctx, sc0.n_mid, sc1.n_mid, sign, precision,
    )?;
    let kernels = PrecisionKernels::for_precision(prec)?;

    let x0_scaled: Vec<f64> = x
        .iter()
        .map(|&xj| (xj - span0.x0) * sc0.inv_gamma + PI)
        .collect();
    let x1_scaled: Vec<f64> = y
        .iter()
        .map(|&yj| (yj - span1.x0) * sc1.inv_gamma + PI)
        .collect();
    let y0_tgt: Vec<f64> = s
        .iter()
        .map(|&sk| (sk - span0.s0) * sc0.s_to_target)
        .collect();
    let y1_tgt: Vec<f64> = t
        .iter()
        .map(|&tk| (tk - span1.s0) * sc1.s_to_target)
        .collect();

    let c_bytes = c_shifted
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let x_bytes = x
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(FftError::SizeOverflow)?;
    let y_bytes = s
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(FftError::SizeOverflow)?;

    let x0_off = checked_align_up(c_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    let x1_off = checked_align_up(
        x0_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let y0_off = checked_align_up(
        x1_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let y1_off = checked_align_up(
        y0_off.checked_add(y_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let dev_p_bytes = y1_off.checked_add(y_bytes).ok_or(FftError::SizeOverflow)?;

    let out_bytes = s
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let mid_bytes = total_mid
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let mid_span = checked_align_up(mid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    let type2_scr = plan2.device_scratch_bytes();
    let scr_bytes = mid_span
        .checked_add(type2_scr)
        .ok_or(FftError::SizeOverflow)?;

    let mut ws = HipWorkspace::with_context(ctx)?;
    let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
        ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
    let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
        message: "HIP NUFFT 2D Type-3 scratch missing".into(),
    })?;

    S::pack_complex_pinned(prec, c_shifted, pin_in);
    // SAFETY: All offsets are 256-byte aligned and in-bounds of `pin_in`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            x0_scaled.as_ptr(),
            pin_in.as_mut_ptr().add(x0_off).cast::<f64>(),
            x0_scaled.len(),
        );
        std::ptr::copy_nonoverlapping(
            x1_scaled.as_ptr(),
            pin_in.as_mut_ptr().add(x1_off).cast::<f64>(),
            x1_scaled.len(),
        );
        std::ptr::copy_nonoverlapping(
            y0_tgt.as_ptr(),
            pin_in.as_mut_ptr().add(y0_off).cast::<f64>(),
            y0_tgt.len(),
        );
        std::ptr::copy_nonoverlapping(
            y1_tgt.as_ptr(),
            pin_in.as_mut_ptr().add(y1_off).cast::<f64>(),
            y1_tgt.len(),
        );
    }

    let spread_params = NufftInterp2dParams {
        n_pts: to_u32(x.len())?,
        g1: to_u32(sc0.n_mid)?,
        g2: to_u32(sc1.n_mid)?,
        width: to_u32(width)?,
        beta,
    };
    let ds_params = NufftDeconvParams {
        n_modes: to_u32(total_mid)?,
        n_grid: to_u32(total_mid)?,
        sign_pos: u32::from(sign > 0),
        _pad: 0,
    };

    flight.record_start()?;

    // SAFETY: Disjoint pooled buffers and sub-ranges stay live through `flight.synchronize()`.
    unsafe {
        flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
        let mut target = DispatchTarget::Flight(flight);

        encode_zero_bytes(&mut target, kernels, scratch, 0, mid_bytes)?;
        target.launch_1d(
            &kernels.nufft_spread_2d,
            &[(dev_p, x0_off), (dev_p, x1_off), (dev_p, 0), (scratch, 0)],
            &spread_params,
            x.len(),
        )?;

        if prec == GpuPrecision::DoubleSingle {
            target.launch_1d(
                &kernels.nufft_double2_to_ds,
                &[(scratch, 0)],
                &ds_params,
                total_mid,
            )?;
        }

        plan2.encode_type2_target(
            &mut target,
            NufftBuf::zero(scratch),
            [NufftBuf::at(dev_p, y0_off), NufftBuf::at(dev_p, y1_off)],
            s.len(),
            NufftBuf::zero(dev_s),
            NufftBuf::at(scratch, mid_span),
        )?;

        flight.download_async(dev_s, pin_out, out_bytes)?;
    }

    flight.record_end()?;
    flight.synchronize()?;

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::unpack_complex_pinned(prec, pin_out, &mut out);

    for k in 0..s.len() {
        let deconv = 1.0
            / (es_hat_phi_angle(y0_tgt[k], width, beta) * es_hat_phi_angle(y1_tgt[k], width, beta));
        out[k] = Complex::new(
            S::from_f64(out[k].re.to_f64() * deconv),
            S::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn type3_3d_centered_hip<S: HipScalar>(
    ctx: &'static HipContext,
    src: [&[f64]; 3],
    spans: [&AxisSpan; 3],
    c_shifted: &[Complex<S>],
    tgt: [&[f64]; 3],
    sign: i32,
    precision: HipFftPrecision,
) -> Result<Vec<Complex<S>>, HipFftError> {
    let [x, y, z] = src;
    let [span0, span1, span2] = spans;
    let [s, t, u] = tgt;

    let prec = S::resolve_precision(ctx, precision);
    let (width, beta) = es_kernel_params(prec);
    let sc0 = Type3AxisScaling::build(span0, width)?;
    let sc1 = Type3AxisScaling::build(span1, width)?;
    let sc2 = Type3AxisScaling::build(span2, width)?;
    let total_mid = sc0
        .n_mid
        .checked_mul(sc1.n_mid)
        .and_then(|v| v.checked_mul(sc2.n_mid))
        .ok_or(FftError::SizeOverflow)?;
    let _ = to_u32(total_mid)?;

    let plan2 = HipNufftPlan3D::<S>::with_context_and_precision(
        ctx, sc0.n_mid, sc1.n_mid, sc2.n_mid, sign, precision,
    )?;
    let kernels = PrecisionKernels::for_precision(prec)?;

    let x0_scaled: Vec<f64> = x
        .iter()
        .map(|&xj| (xj - span0.x0) * sc0.inv_gamma + PI)
        .collect();
    let x1_scaled: Vec<f64> = y
        .iter()
        .map(|&yj| (yj - span1.x0) * sc1.inv_gamma + PI)
        .collect();
    let x2_scaled: Vec<f64> = z
        .iter()
        .map(|&zj| (zj - span2.x0) * sc2.inv_gamma + PI)
        .collect();
    let y0_tgt: Vec<f64> = s
        .iter()
        .map(|&sk| (sk - span0.s0) * sc0.s_to_target)
        .collect();
    let y1_tgt: Vec<f64> = t
        .iter()
        .map(|&tk| (tk - span1.s0) * sc1.s_to_target)
        .collect();
    let y2_tgt: Vec<f64> = u
        .iter()
        .map(|&uk| (uk - span2.s0) * sc2.s_to_target)
        .collect();

    let c_bytes = c_shifted
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let x_bytes = x
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(FftError::SizeOverflow)?;
    let y_bytes = s
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(FftError::SizeOverflow)?;

    let x0_off = checked_align_up(c_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    let x1_off = checked_align_up(
        x0_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let x2_off = checked_align_up(
        x1_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let y0_off = checked_align_up(
        x2_off.checked_add(x_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let y1_off = checked_align_up(
        y0_off.checked_add(y_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let y2_off = checked_align_up(
        y1_off.checked_add(y_bytes).ok_or(FftError::SizeOverflow)?,
        SUB_BUFFER_ALIGN,
    )
    .ok_or(FftError::SizeOverflow)?;
    let dev_p_bytes = y2_off.checked_add(y_bytes).ok_or(FftError::SizeOverflow)?;

    let out_bytes = s
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let mid_bytes = total_mid
        .checked_mul(prec.complex_bytes())
        .ok_or(FftError::SizeOverflow)?;
    let mid_span = checked_align_up(mid_bytes, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
    let type2_scr = plan2.device_scratch_bytes();
    let scr_bytes = mid_span
        .checked_add(type2_scr)
        .ok_or(FftError::SizeOverflow)?;

    let mut ws = HipWorkspace::with_context(ctx)?;
    let (flight, pin_in, pin_out, dev_p, dev_s, scratch) =
        ws.acquire_io(dev_p_bytes, out_bytes, dev_p_bytes, out_bytes, scr_bytes)?;
    let scratch = scratch.ok_or_else(|| HipError::InvalidArgument {
        message: "HIP NUFFT 3D Type-3 scratch missing".into(),
    })?;

    S::pack_complex_pinned(prec, c_shifted, pin_in);
    // SAFETY: All offsets are 256-byte aligned and in-bounds of `pin_in`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            x0_scaled.as_ptr(),
            pin_in.as_mut_ptr().add(x0_off).cast::<f64>(),
            x0_scaled.len(),
        );
        std::ptr::copy_nonoverlapping(
            x1_scaled.as_ptr(),
            pin_in.as_mut_ptr().add(x1_off).cast::<f64>(),
            x1_scaled.len(),
        );
        std::ptr::copy_nonoverlapping(
            x2_scaled.as_ptr(),
            pin_in.as_mut_ptr().add(x2_off).cast::<f64>(),
            x2_scaled.len(),
        );
        std::ptr::copy_nonoverlapping(
            y0_tgt.as_ptr(),
            pin_in.as_mut_ptr().add(y0_off).cast::<f64>(),
            y0_tgt.len(),
        );
        std::ptr::copy_nonoverlapping(
            y1_tgt.as_ptr(),
            pin_in.as_mut_ptr().add(y1_off).cast::<f64>(),
            y1_tgt.len(),
        );
        std::ptr::copy_nonoverlapping(
            y2_tgt.as_ptr(),
            pin_in.as_mut_ptr().add(y2_off).cast::<f64>(),
            y2_tgt.len(),
        );
    }

    let spread_params = NufftInterp3dParams {
        n_pts: to_u32(x.len())?,
        g1: to_u32(sc0.n_mid)?,
        g2: to_u32(sc1.n_mid)?,
        g3: to_u32(sc2.n_mid)?,
        width: to_u32(width)?,
        _pad: 0,
        beta,
    };
    let ds_params = NufftDeconvParams {
        n_modes: to_u32(total_mid)?,
        n_grid: to_u32(total_mid)?,
        sign_pos: u32::from(sign > 0),
        _pad: 0,
    };

    flight.record_start()?;

    // SAFETY: Disjoint pooled buffers and sub-ranges stay live through `flight.synchronize()`.
    unsafe {
        flight.upload_async(pin_in, dev_p, dev_p_bytes)?;
        let mut target = DispatchTarget::Flight(flight);

        encode_zero_bytes(&mut target, kernels, scratch, 0, mid_bytes)?;
        target.launch_1d(
            &kernels.nufft_spread_3d,
            &[
                (dev_p, x0_off),
                (dev_p, x1_off),
                (dev_p, x2_off),
                (dev_p, 0),
                (scratch, 0),
            ],
            &spread_params,
            x.len(),
        )?;

        if prec == GpuPrecision::DoubleSingle {
            target.launch_1d(
                &kernels.nufft_double2_to_ds,
                &[(scratch, 0)],
                &ds_params,
                total_mid,
            )?;
        }

        plan2.encode_type2_target(
            &mut target,
            NufftBuf::zero(scratch),
            [
                NufftBuf::at(dev_p, y0_off),
                NufftBuf::at(dev_p, y1_off),
                NufftBuf::at(dev_p, y2_off),
            ],
            s.len(),
            NufftBuf::zero(dev_s),
            NufftBuf::at(scratch, mid_span),
        )?;

        flight.download_async(dev_s, pin_out, out_bytes)?;
    }

    flight.record_end()?;
    flight.synchronize()?;

    let mut out = vec![Complex::new(S::ZERO, S::ZERO); s.len()];
    S::unpack_complex_pinned(prec, pin_out, &mut out);

    for k in 0..s.len() {
        let deconv = 1.0
            / (es_hat_phi_angle(y0_tgt[k], width, beta)
                * es_hat_phi_angle(y1_tgt[k], width, beta)
                * es_hat_phi_angle(y2_tgt[k], width, beta));
        out[k] = Complex::new(
            S::from_f64(out[k].re.to_f64() * deconv),
            S::from_f64(out[k].im.to_f64() * deconv),
        );
    }

    Ok(out)
}

/// One-shot AMD HIP GPU 1D Type-3 NUFFT evaluating
/// $f_k = \sum_j c_j \exp(i \cdot \text{sign} \cdot s_k x_j)$ using [`HipFftPrecision::Auto`].
///
/// # Errors
///
/// Returns [`HipFftError::Spectral`] on mismatched lengths, invalid `sign`, or non-finite
/// coordinates, [`HipFftError::Fft`] / [`HipFftError::ExceedsGpuLimit`] on grid overflow, or
/// [`HipFftError::Hip`] if no HIP GPU is available.
pub fn hip_nufft1d3<S: HipScalar>(
    x: &[f64],
    strengths: &[Complex<S>],
    targets: &[f64],
    sign: i32,
) -> Result<Vec<Complex<S>>, HipFftError> {
    hip_nufft1d3_with_precision(x, strengths, targets, sign, HipFftPrecision::Auto)
}

/// One-shot AMD HIP GPU 1D Type-3 NUFFT with explicit [`HipFftPrecision`].
///
/// # Errors
///
/// See [`hip_nufft1d3`].
pub fn hip_nufft1d3_with_precision<S: HipScalar>(
    x: &[f64],
    strengths: &[Complex<S>],
    targets: &[f64],
    sign: i32,
    precision: HipFftPrecision,
) -> Result<Vec<Complex<S>>, HipFftError> {
    validate_sign(sign)?;

    if x.len() != strengths.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    validate_finite_f64(x, "NUFFT source coordinates must be finite")?;
    validate_finite_f64(targets, "NUFFT target frequencies must be finite")?;

    let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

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
            let phase = cis_sign(span.s0 * (xj - span.x0), sign);
            let prod = Complex64::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
            sum_re += prod.re;
            sum_im += prod.im;
        }

        let total = Complex64::new(sum_re, sum_im);
        let mut out = Vec::with_capacity(targets.len());

        for &sk in targets {
            let z = total * cis_sign(sk * span.x0, sign);
            out.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
        }

        return Ok(out);
    }

    let mut c_shifted = Vec::with_capacity(x.len());
    for (&xj, &cj) in x.iter().zip(strengths.iter()) {
        let phase = cis_sign(span.s0 * (xj - span.x0), sign);
        let z = Complex64::new(cj.re.to_f64(), cj.im.to_f64()) * phase;
        c_shifted.push(Complex::new(S::from_f64(z.re), S::from_f64(z.im)));
    }

    let mut out = type3_1d_centered_hip(ctx, x, &span, &c_shifted, targets, sign, precision)?;

    for (dst, &sk) in out.iter_mut().zip(targets.iter()) {
        let post = cis_sign(sk * span.x0, sign);
        let z = Complex64::new(dst.re.to_f64(), dst.im.to_f64()) * post;
        *dst = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot AMD HIP GPU 2D Type-3 NUFFT evaluating
/// $f_k = \sum_j c_j \exp(i \cdot \text{sign} \cdot (s_k x_j + t_k y_j))$ using
/// [`HipFftPrecision::Auto`].
///
/// # Errors
///
/// See [`hip_nufft1d3`].
pub fn hip_nufft2d3<S: HipScalar>(
    x: &[f64],
    y: &[f64],
    strengths: &[Complex<S>],
    s: &[f64],
    t: &[f64],
    sign: i32,
) -> Result<Vec<Complex<S>>, HipFftError> {
    hip_nufft2d3_with_precision(x, y, strengths, s, t, sign, HipFftPrecision::Auto)
}

/// One-shot AMD HIP GPU 2D Type-3 NUFFT with explicit [`HipFftPrecision`].
///
/// # Errors
///
/// See [`hip_nufft1d3`].
pub fn hip_nufft2d3_with_precision<S: HipScalar>(
    x: &[f64],
    y: &[f64],
    strengths: &[Complex<S>],
    s: &[f64],
    t: &[f64],
    sign: i32,
    precision: HipFftPrecision,
) -> Result<Vec<Complex<S>>, HipFftError> {
    validate_sign(sign)?;

    if x.len() != y.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if s.len() != t.len() {
        return Err(SpectralError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        }
        .into());
    }

    validate_finite_f64(x, "NUFFT source coordinates must be finite")?;
    validate_finite_f64(y, "NUFFT source coordinates must be finite")?;
    validate_finite_f64(s, "NUFFT target frequencies must be finite")?;
    validate_finite_f64(t, "NUFFT target frequencies must be finite")?;

    let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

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
        let angle = span0.s0 * (x[j] - span0.x0) + span1.s0 * (y[j] - span1.x0);
        let z = Complex64::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_sign(angle, sign);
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
        (true, false) => type3_1d_centered_hip(ctx, x, &span0, &c_shifted, s, sign, precision)?,
        (false, true) => type3_1d_centered_hip(ctx, y, &span1, &c_shifted, t, sign, precision)?,
        (true, true) => type3_2d_centered_hip(
            ctx,
            [x, y],
            [&span0, &span1],
            &c_shifted,
            [s, t],
            sign,
            precision,
        )?,
    };

    for k in 0..s.len() {
        let angle = s[k] * span0.x0 + t[k] * span1.x0;
        let z = Complex64::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_sign(angle, sign);
        out[k] = Complex::new(S::from_f64(z.re), S::from_f64(z.im));
    }

    Ok(out)
}

/// One-shot AMD HIP GPU 3D Type-3 NUFFT evaluating
/// $f_k = \sum_j c_j \exp(i \cdot \text{sign} \cdot (s_k x_j + t_k y_j + u_k z_j))$ using
/// [`HipFftPrecision::Auto`].
///
/// # Errors
///
/// See [`hip_nufft1d3`].
#[allow(clippy::too_many_arguments)]
pub fn hip_nufft3d3<S: HipScalar>(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    strengths: &[Complex<S>],
    s: &[f64],
    t: &[f64],
    u: &[f64],
    sign: i32,
) -> Result<Vec<Complex<S>>, HipFftError> {
    hip_nufft3d3_with_precision(x, y, z, strengths, s, t, u, sign, HipFftPrecision::Auto)
}

/// One-shot AMD HIP GPU 3D Type-3 NUFFT with explicit [`HipFftPrecision`].
///
/// # Errors
///
/// See [`hip_nufft1d3`].
#[allow(clippy::too_many_arguments)]
pub fn hip_nufft3d3_with_precision<S: HipScalar>(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    strengths: &[Complex<S>],
    s: &[f64],
    t: &[f64],
    u: &[f64],
    sign: i32,
    precision: HipFftPrecision,
) -> Result<Vec<Complex<S>>, HipFftError> {
    validate_sign(sign)?;

    if x.len() != y.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        }
        .into());
    }

    if x.len() != z.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        }
        .into());
    }

    if x.len() != strengths.len() {
        return Err(SpectralError::LengthMismatch {
            expected: x.len(),
            actual: strengths.len(),
        }
        .into());
    }

    if s.len() != t.len() {
        return Err(SpectralError::LengthMismatch {
            expected: s.len(),
            actual: t.len(),
        }
        .into());
    }

    if s.len() != u.len() {
        return Err(SpectralError::LengthMismatch {
            expected: s.len(),
            actual: u.len(),
        }
        .into());
    }

    validate_finite_f64(x, "NUFFT source coordinates must be finite")?;
    validate_finite_f64(y, "NUFFT source coordinates must be finite")?;
    validate_finite_f64(z, "NUFFT source coordinates must be finite")?;
    validate_finite_f64(s, "NUFFT target frequencies must be finite")?;
    validate_finite_f64(t, "NUFFT target frequencies must be finite")?;
    validate_finite_f64(u, "NUFFT target frequencies must be finite")?;

    let ctx = HipContext::global().ok_or(HipError::Unavailable)?;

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
        let angle = span0.s0 * (x[j] - span0.x0)
            + span1.s0 * (y[j] - span1.x0)
            + span2.s0 * (z[j] - span2.x0);
        let zval = Complex64::new(strengths[j].re.to_f64(), strengths[j].im.to_f64())
            * cis_sign(angle, sign);
        c_shifted.push(Complex::new(S::from_f64(zval.re), S::from_f64(zval.im)));
    }

    let mut out = match (span0.is_active(), span1.is_active(), span2.is_active()) {
        (false, false, false) => {
            let mut sum_re = 0.0_f64;
            let mut sum_im = 0.0_f64;
            for &zv in &c_shifted {
                sum_re += zv.re.to_f64();
                sum_im += zv.im.to_f64();
            }
            vec![Complex::new(S::from_f64(sum_re), S::from_f64(sum_im)); s.len()]
        }
        (true, false, false) => {
            type3_1d_centered_hip(ctx, x, &span0, &c_shifted, s, sign, precision)?
        }
        (false, true, false) => {
            type3_1d_centered_hip(ctx, y, &span1, &c_shifted, t, sign, precision)?
        }
        (false, false, true) => {
            type3_1d_centered_hip(ctx, z, &span2, &c_shifted, u, sign, precision)?
        }
        (true, true, false) => type3_2d_centered_hip(
            ctx,
            [x, y],
            [&span0, &span1],
            &c_shifted,
            [s, t],
            sign,
            precision,
        )?,
        (true, false, true) => type3_2d_centered_hip(
            ctx,
            [x, z],
            [&span0, &span2],
            &c_shifted,
            [s, u],
            sign,
            precision,
        )?,
        (false, true, true) => type3_2d_centered_hip(
            ctx,
            [y, z],
            [&span1, &span2],
            &c_shifted,
            [t, u],
            sign,
            precision,
        )?,
        (true, true, true) => type3_3d_centered_hip(
            ctx,
            [x, y, z],
            [&span0, &span1, &span2],
            &c_shifted,
            [s, t, u],
            sign,
            precision,
        )?,
    };

    for k in 0..s.len() {
        let angle = s[k] * span0.x0 + t[k] * span1.x0 + u[k] * span2.x0;
        let zval = Complex64::new(out[k].re.to_f64(), out[k].im.to_f64()) * cis_sign(angle, sign);
        out[k] = Complex::new(S::from_f64(zval.re), S::from_f64(zval.im));
    }

    Ok(out)
}
