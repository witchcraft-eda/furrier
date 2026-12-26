//! AArch64 NEON fused RFFT/IRFFT codelets for `N = 16` and `N = 32`.

#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

// ---- N = 16 (HALF = 8) ----

#[inline]
pub(crate) fn try_rfft_forward_16<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    assert!(input.len() >= 16 && output.len() >= 9 && twiddles_fwd.len() >= 8);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), 16);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 9);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 8);
            rfft_forward_16_f64(inp, out, tw);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), 16);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 9);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 8);
            rfft_forward_16_f32(inp, out, tw);
        }
        return true;
    }

    false
}

fn rfft_forward_16_f64(input: &[f64], output: &mut [Complex<f64>], twiddles_fwd: &[Complex<f64>]) {
    let ip = input.as_ptr();
    let tp = twiddles_fwd.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr().cast::<f64>();

    unsafe {
        let v0 = vld2q_f64(ip);
        let v1 = vld2q_f64(ip.add(4));
        let v2 = vld2q_f64(ip.add(8));
        let v3 = vld2q_f64(ip.add(12));

        let z = bfly8_inreg_f64(
            [(v0.0, v0.1), (v1.0, v1.1), (v2.0, v2.1), (v3.0, v3.1)],
            false,
        );

        let z0_re = vgetq_lane_f64::<0>(z[0].0);
        let z0_im = vgetq_lane_f64::<0>(z[0].1);
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[8] = Complex::new(z0_re - z0_im, 0.0);

        let half_v = vdupq_n_f64(0.5);

        // k = 1, 2 paired with 7, 6
        let a0_r = vextq_f64::<1>(z[0].0, z[1].0);
        let a0_i = vextq_f64::<1>(z[0].1, z[1].1);
        let b0_r = rev_f64x2(z[3].0);
        let b0_i = rev_f64x2(z[3].1);
        let w0 = vld2q_f64(tp.add(2));
        let (k0r, k0i, m0r, m0i) =
            rfft_unpack_pair_f64x2(a0_r, a0_i, b0_r, b0_i, w0.0, w0.1, half_v);
        vst2q_f64(op.add(2), float64x2x2_t(k0r, k0i));
        vst2q_f64(op.add(12), float64x2x2_t(rev_f64x2(m0r), rev_f64x2(m0i)));

        // k = 3, 4 paired with 5, 4
        let a1_r = vextq_f64::<1>(z[1].0, z[2].0);
        let a1_i = vextq_f64::<1>(z[1].1, z[2].1);
        let b1_r = rev_f64x2(z[2].0);
        let b1_i = rev_f64x2(z[2].1);
        let w1 = vld2q_f64(tp.add(6));
        let (k1r, k1i, m1r, m1i) =
            rfft_unpack_pair_f64x2(a1_r, a1_i, b1_r, b1_i, w1.0, w1.1, half_v);
        vst2q_f64(op.add(6), float64x2x2_t(k1r, k1i));
        vst2q_f64(op.add(8), float64x2x2_t(rev_f64x2(m1r), rev_f64x2(m1i)));
    }
}

fn rfft_forward_16_f32(input: &[f32], output: &mut [Complex<f32>], twiddles_fwd: &[Complex<f32>]) {
    let ip = input.as_ptr();
    let tp = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr().cast::<f32>();

    unsafe {
        let a = vld2q_f32(ip);
        let b = vld2q_f32(ip.add(8));
        let z = bfly8_inreg_f32((a.0, a.1), (b.0, b.1), false);

        let z0_re = vgetq_lane_f32::<0>(z[0].0);
        let z0_im = vgetq_lane_f32::<0>(z[0].1);
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[8] = Complex::new(z0_re - z0_im, 0.0);

        let half_v = vdupq_n_f32(0.5);
        let ar = vextq_f32::<1>(z[0].0, z[1].0);
        let ai = vextq_f32::<1>(z[0].1, z[1].1);
        let br = rev_f32x4(z[1].0);
        let bi = rev_f32x4(z[1].1);
        let w = vld2q_f32(tp.add(2));

        let (kr, ki, mkr, mki) = rfft_unpack_pair_f32x4(ar, ai, br, bi, w.0, w.1, half_v);

        vst2q_f32(op.add(2), float32x4x2_t(kr, ki));
        vst2q_f32(op.add(8), float32x4x2_t(rev_f32x4(mkr), rev_f32x4(mki)));
    }
}

#[inline]
pub(crate) fn try_irfft_inverse_16<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    assert!(spectrum.len() >= 9 && output.len() >= 16 && twiddles_fwd.len() >= 8);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 9);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), 16);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 8);
            if let Some(s) = scale {
                irfft_inverse_16_f64::<true>(spec, out, tw, s.to_f64());
            } else {
                irfft_inverse_16_f64::<false>(spec, out, tw, 1.0);
            }
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 9);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), 16);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 8);
            if let Some(s) = scale {
                irfft_inverse_16_f32::<true>(spec, out, tw, s.to_f64() as f32);
            } else {
                irfft_inverse_16_f32::<false>(spec, out, tw, 1.0);
            }
        }
        return true;
    }

    false
}

fn irfft_inverse_16_f64<const SCALED: bool>(
    spectrum: &[Complex<f64>],
    output: &mut [f64],
    twiddles_fwd: &[Complex<f64>],
    scale: f64,
) {
    let sp = spectrum.as_ptr().cast::<f64>();
    let tp = twiddles_fwd.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr();
    let dc = spectrum[0].re;
    let nyq = spectrum[8].re;
    let (z0r, z0i) = if SCALED {
        ((dc + nyq) * scale, (dc - nyq) * scale)
    } else {
        (dc + nyq, dc - nyq)
    };

    unsafe {
        let sv = vdupq_n_f64(scale);

        let a0 = vld2q_f64(sp.add(2));
        let b0 = vld2q_f64(sp.add(12));
        let w0 = vld2q_f64(tp.add(2));
        let (k0r, k0i, m0r, m0i) = rfft_pack_pair_f64x2::<SCALED>(
            a0.0,
            a0.1,
            rev_f64x2(b0.0),
            rev_f64x2(b0.1),
            w0.0,
            w0.1,
            sv,
        );

        let a1 = vld2q_f64(sp.add(6));
        let b1 = vld2q_f64(sp.add(8));
        let w1 = vld2q_f64(tp.add(6));
        let (k1r, k1i, m1r, m1i) = rfft_pack_pair_f64x2::<SCALED>(
            a1.0,
            a1.1,
            rev_f64x2(b1.0),
            rev_f64x2(b1.1),
            w1.0,
            w1.1,
            sv,
        );

        let z0 = (
            vextq_f64::<1>(vdupq_n_f64(z0r), k0r),
            vextq_f64::<1>(vdupq_n_f64(z0i), k0i),
        );
        let z1 = (vextq_f64::<1>(k0r, k1r), vextq_f64::<1>(k0i, k1i));
        let z2 = (rev_f64x2(m1r), rev_f64x2(m1i));
        let z3 = (rev_f64x2(m0r), rev_f64x2(m0i));

        let out = bfly8_inreg_f64([z0, z1, z2, z3], true);

        vst2q_f64(op, float64x2x2_t(out[0].0, out[0].1));
        vst2q_f64(op.add(4), float64x2x2_t(out[1].0, out[1].1));
        vst2q_f64(op.add(8), float64x2x2_t(out[2].0, out[2].1));
        vst2q_f64(op.add(12), float64x2x2_t(out[3].0, out[3].1));
    }
}

fn irfft_inverse_16_f32<const SCALED: bool>(
    spectrum: &[Complex<f32>],
    output: &mut [f32],
    twiddles_fwd: &[Complex<f32>],
    scale: f32,
) {
    let sp = spectrum.as_ptr().cast::<f32>();
    let tp = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();
    let dc = spectrum[0].re;
    let nyq = spectrum[8].re;
    let (z0r, z0i) = if SCALED {
        ((dc + nyq) * scale, (dc - nyq) * scale)
    } else {
        (dc + nyq, dc - nyq)
    };

    unsafe {
        let sv = vdupq_n_f32(scale);
        let a = vld2q_f32(sp.add(2));
        let b = vld2q_f32(sp.add(8));
        let w = vld2q_f32(tp.add(2));

        let (kr, ki, mkr, mki) =
            rfft_pack_pair_f32x4::<SCALED>(a.0, a.1, rev_f32x4(b.0), rev_f32x4(b.1), w.0, w.1, sv);

        let z0 = (
            vextq_f32::<3>(vdupq_n_f32(z0r), kr),
            vextq_f32::<3>(vdupq_n_f32(z0i), ki),
        );
        let z1 = (rev_f32x4(mkr), rev_f32x4(mki));

        let out = bfly8_inreg_f32(z0, z1, true);

        vst2q_f32(op, float32x4x2_t(out[0].0, out[0].1));
        vst2q_f32(op.add(8), float32x4x2_t(out[1].0, out[1].1));
    }
}

// ---- N = 32 (HALF = 16) ----

#[inline]
pub(crate) fn try_rfft_forward_32<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    assert!(input.len() >= 32 && output.len() >= 17 && twiddles_fwd.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), 32);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 16);
            rfft_forward_32_f64(inp, out, tw);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), 32);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 17);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 16);
            rfft_forward_32_f32(inp, out, tw);
        }
        return true;
    }

    false
}

fn rfft_forward_32_f64(input: &[f64], output: &mut [Complex<f64>], twiddles_fwd: &[Complex<f64>]) {
    let ip = input.as_ptr();
    let tp = twiddles_fwd.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr().cast::<f64>();

    unsafe {
        let inp_z = [
            {
                let v = vld2q_f64(ip);
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(4));
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(8));
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(12));
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(16));
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(20));
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(24));
                (v.0, v.1)
            },
            {
                let v = vld2q_f64(ip.add(28));
                (v.0, v.1)
            },
        ];

        let z = fft_16_inreg_f64(inp_z, false);

        let z0_re = vgetq_lane_f64::<0>(z[0].0);
        let z0_im = vgetq_lane_f64::<0>(z[0].1);
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[16] = Complex::new(z0_re - z0_im, 0.0);

        let half_v = vdupq_n_f64(0.5);

        for p in 0..4usize {
            let k = 2 * p + 1;
            let mk_lo = 16 - (k + 1);
            let ar = vextq_f64::<1>(z[p].0, z[p + 1].0);
            let ai = vextq_f64::<1>(z[p].1, z[p + 1].1);
            let br = rev_f64x2(z[7 - p].0);
            let bi = rev_f64x2(z[7 - p].1);
            let w = vld2q_f64(tp.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_unpack_pair_f64x2(ar, ai, br, bi, w.0, w.1, half_v);

            vst2q_f64(op.add(2 * k), float64x2x2_t(kr, ki));
            vst2q_f64(
                op.add(2 * mk_lo),
                float64x2x2_t(rev_f64x2(mkr), rev_f64x2(mki)),
            );
        }
    }
}

fn rfft_forward_32_f32(input: &[f32], output: &mut [Complex<f32>], twiddles_fwd: &[Complex<f32>]) {
    let ip = input.as_ptr();
    let tp = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr().cast::<f32>();

    unsafe {
        let r0 = vld2q_f32(ip);
        let r1 = vld2q_f32(ip.add(8));
        let r2 = vld2q_f32(ip.add(16));
        let r3 = vld2q_f32(ip.add(24));

        let z = fft_16_inreg_f32(
            [(r0.0, r0.1), (r1.0, r1.1), (r2.0, r2.1), (r3.0, r3.1)],
            false,
        );

        let z0_re = vgetq_lane_f32::<0>(z[0].0);
        let z0_im = vgetq_lane_f32::<0>(z[0].1);
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[16] = Complex::new(z0_re - z0_im, 0.0);

        let half_v = vdupq_n_f32(0.5);

        // k = 1..5 paired with 15..11
        let a0_r = vextq_f32::<1>(z[0].0, z[1].0);
        let a0_i = vextq_f32::<1>(z[0].1, z[1].1);
        let b0_r = rev_f32x4(z[3].0);
        let b0_i = rev_f32x4(z[3].1);
        let w0 = vld2q_f32(tp.add(2));
        let (k0r, k0i, m0r, m0i) =
            rfft_unpack_pair_f32x4(a0_r, a0_i, b0_r, b0_i, w0.0, w0.1, half_v);
        vst2q_f32(op.add(2), float32x4x2_t(k0r, k0i));
        vst2q_f32(op.add(24), float32x4x2_t(rev_f32x4(m0r), rev_f32x4(m0i)));

        // k = 5..9 paired with 11..7
        let a1_r = vextq_f32::<1>(z[1].0, z[2].0);
        let a1_i = vextq_f32::<1>(z[1].1, z[2].1);
        let b1_r = rev_f32x4(z[2].0);
        let b1_i = rev_f32x4(z[2].1);
        let w1 = vld2q_f32(tp.add(10));
        let (k1r, k1i, m1r, m1i) =
            rfft_unpack_pair_f32x4(a1_r, a1_i, b1_r, b1_i, w1.0, w1.1, half_v);
        vst2q_f32(op.add(10), float32x4x2_t(k1r, k1i));
        vst2q_f32(op.add(16), float32x4x2_t(rev_f32x4(m1r), rev_f32x4(m1i)));
    }
}

#[inline]
pub(crate) fn try_irfft_inverse_32<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    assert!(spectrum.len() >= 17 && output.len() >= 32 && twiddles_fwd.len() >= 16);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 17);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), 32);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 16);
            if let Some(s) = scale {
                irfft_inverse_32_f64::<true>(spec, out, tw, s.to_f64());
            } else {
                irfft_inverse_32_f64::<false>(spec, out, tw, 1.0);
            }
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 17);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), 32);
            let tw = core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 16);
            if let Some(s) = scale {
                irfft_inverse_32_f32::<true>(spec, out, tw, s.to_f64() as f32);
            } else {
                irfft_inverse_32_f32::<false>(spec, out, tw, 1.0);
            }
        }
        return true;
    }

    false
}

fn irfft_inverse_32_f64<const SCALED: bool>(
    spectrum: &[Complex<f64>],
    output: &mut [f64],
    twiddles_fwd: &[Complex<f64>],
    scale: f64,
) {
    let sp = spectrum.as_ptr().cast::<f64>();
    let tp = twiddles_fwd.as_ptr().cast::<f64>();
    let op = output.as_mut_ptr();
    let dc = spectrum[0].re;
    let nyq = spectrum[16].re;
    let (z0r, z0i) = if SCALED {
        ((dc + nyq) * scale, (dc - nyq) * scale)
    } else {
        (dc + nyq, dc - nyq)
    };

    unsafe {
        let sv = vdupq_n_f64(scale);
        let zero = vdupq_n_f64(0.0);
        let mut k_arr = [(zero, zero); 4];
        let mut z = [(zero, zero); 8];

        for p in 0..4usize {
            let k = 2 * p + 1;
            let mk_lo = 16 - (k + 1);
            let a = vld2q_f64(sp.add(2 * k));
            let b = vld2q_f64(sp.add(2 * mk_lo));
            let w = vld2q_f64(tp.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_pack_pair_f64x2::<SCALED>(
                a.0,
                a.1,
                rev_f64x2(b.0),
                rev_f64x2(b.1),
                w.0,
                w.1,
                sv,
            );

            k_arr[p] = (kr, ki);
            z[7 - p] = (rev_f64x2(mkr), rev_f64x2(mki));
        }

        z[0] = (
            vextq_f64::<1>(vdupq_n_f64(z0r), k_arr[0].0),
            vextq_f64::<1>(vdupq_n_f64(z0i), k_arr[0].1),
        );
        z[1] = (
            vextq_f64::<1>(k_arr[0].0, k_arr[1].0),
            vextq_f64::<1>(k_arr[0].1, k_arr[1].1),
        );
        z[2] = (
            vextq_f64::<1>(k_arr[1].0, k_arr[2].0),
            vextq_f64::<1>(k_arr[1].1, k_arr[2].1),
        );
        z[3] = (
            vextq_f64::<1>(k_arr[2].0, k_arr[3].0),
            vextq_f64::<1>(k_arr[2].1, k_arr[3].1),
        );

        let out = fft_16_inreg_f64(z, true);

        for (i, &(or, oi)) in out.iter().enumerate() {
            vst2q_f64(op.add(4 * i), float64x2x2_t(or, oi));
        }
    }
}

fn irfft_inverse_32_f32<const SCALED: bool>(
    spectrum: &[Complex<f32>],
    output: &mut [f32],
    twiddles_fwd: &[Complex<f32>],
    scale: f32,
) {
    let sp = spectrum.as_ptr().cast::<f32>();
    let tp = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();
    let dc = spectrum[0].re;
    let nyq = spectrum[16].re;
    let (z0r, z0i) = if SCALED {
        ((dc + nyq) * scale, (dc - nyq) * scale)
    } else {
        (dc + nyq, dc - nyq)
    };

    unsafe {
        let sv = vdupq_n_f32(scale);

        let a0 = vld2q_f32(sp.add(2));
        let b0 = vld2q_f32(sp.add(24));
        let w0 = vld2q_f32(tp.add(2));
        let (k0r, k0i, m0r, m0i) = rfft_pack_pair_f32x4::<SCALED>(
            a0.0,
            a0.1,
            rev_f32x4(b0.0),
            rev_f32x4(b0.1),
            w0.0,
            w0.1,
            sv,
        );

        let a1 = vld2q_f32(sp.add(10));
        let b1 = vld2q_f32(sp.add(16));
        let w1 = vld2q_f32(tp.add(10));
        let (k1r, k1i, m1r, m1i) = rfft_pack_pair_f32x4::<SCALED>(
            a1.0,
            a1.1,
            rev_f32x4(b1.0),
            rev_f32x4(b1.1),
            w1.0,
            w1.1,
            sv,
        );

        let z = [
            (
                vextq_f32::<3>(vdupq_n_f32(z0r), k0r),
                vextq_f32::<3>(vdupq_n_f32(z0i), k0i),
            ),
            (vextq_f32::<3>(k0r, k1r), vextq_f32::<3>(k0i, k1i)),
            (rev_f32x4(m1r), rev_f32x4(m1i)),
            (rev_f32x4(m0r), rev_f32x4(m0i)),
        ];

        let out = fft_16_inreg_f32(z, true);

        vst2q_f32(op, float32x4x2_t(out[0].0, out[0].1));
        vst2q_f32(op.add(8), float32x4x2_t(out[1].0, out[1].1));
        vst2q_f32(op.add(16), float32x4x2_t(out[2].0, out[2].1));
        vst2q_f32(op.add(24), float32x4x2_t(out[3].0, out[3].1));
    }
}
