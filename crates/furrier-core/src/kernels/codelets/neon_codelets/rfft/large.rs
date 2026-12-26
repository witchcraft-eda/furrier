//! AArch64 NEON fused RFFT/IRFFT codelets for `N = 64`, `128`, and `256`.

#![deny(unsafe_op_in_unsafe_fn)]

use super::*;

// ---- N = 64 (HALF = 32) ----

#[inline]
pub(crate) fn try_rfft_forward_64<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    assert!(input.len() >= 64 && output.len() >= 33 && twiddles_fwd.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), 64);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 33);
            let tw = &*(tw32.as_ptr().cast::<[Complex<f64>; 24]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 32);
            rfft_forward_64_f64(inp, out, tw, tw_r);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), 64);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 33);
            let tw = &*(tw32.as_ptr().cast::<[Complex<f32>; 24]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 32);
            rfft_forward_64_f32(inp, out, tw, tw_r);
        }
        return true;
    }

    false
}

fn rfft_forward_64_f64(
    input: &[f64],
    output: &mut [Complex<f64>],
    tw32: &[Complex<f64>; 24],
    twiddles_fwd: &[Complex<f64>],
) {
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 32];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 32];
    let ip = input.as_ptr();
    let tw_ptr = tw32.as_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();

    unsafe {
        // Pass 1: 4x8 vertical radix-4 directly from `input` -> twiddle -> SoA `tmp_re/im`
        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let s0 = vld2q_f64(ip.add(2 * col));
            let s1 = vld2q_f64(ip.add(2 * (8 + col)));
            let s2 = vld2q_f64(ip.add(2 * (16 + col)));
            let s3 = vld2q_f64(ip.add(2 * (24 + col)));
            let mut y = bfly4_f64x2(s0.0, s0.1, s1.0, s1.1, s2.0, s2.1, s3.0, s3.1, false);

            let w1 = vld2q_f64(tw_ptr.add(2 * col));
            let w2 = vld2q_f64(tw_ptr.add(2 * (8 + col)));
            let w3 = vld2q_f64(tw_ptr.add(2 * (16 + col)));
            y[1] = cmul_dir_f64x2(y[1].0, y[1].1, w1.0, w1.1, false);
            y[2] = cmul_dir_f64x2(y[2].0, y[2].1, w2.0, w2.1, false);
            y[3] = cmul_dir_f64x2(y[3].0, y[3].1, w3.0, w3.1, false);

            let off0 = 4 * col;
            let off1 = 4 * (col + 1);
            vst1q_f64(tr.add(off0), vtrn1q_f64(y[0].0, y[1].0));
            vst1q_f64(ti.add(off0), vtrn1q_f64(y[0].1, y[1].1));
            vst1q_f64(tr.add(off0 + 2), vtrn1q_f64(y[2].0, y[3].0));
            vst1q_f64(ti.add(off0 + 2), vtrn1q_f64(y[2].1, y[3].1));

            vst1q_f64(tr.add(off1), vtrn2q_f64(y[0].0, y[1].0));
            vst1q_f64(ti.add(off1), vtrn2q_f64(y[0].1, y[1].1));
            vst1q_f64(tr.add(off1 + 2), vtrn2q_f64(y[2].0, y[3].0));
            vst1q_f64(ti.add(off1 + 2), vtrn2q_f64(y[2].1, y[3].1));
        }

        // Pass 2: vertical radix-8 in place on SoA `tmp_re/im` (pure `vld1q`/`vst1q`)
        let zero = vdupq_n_f64(0.0);
        for k_pair in 0..2usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 4 * n2 + k_off;
                *slot = (vld1q_f64(tr.add(off)), vld1q_f64(ti.add(off)));
            }

            let out = bfly8_f64x2(x, false);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                let off = 4 * k2 + k_off;
                vst1q_f64(tr.add(off), or);
                vst1q_f64(ti.add(off), oi);
            }
        }

        rfft_unpack_soa_to_aos_f64::<32>(tr, ti, twiddles_fwd, output);
    }
}

/// Zero-stack-buffer fused NEON `f32` 64-point RFFT (`half = 32` stays 100% in registers!).
fn rfft_forward_64_f32(
    input: &[f32],
    output: &mut [Complex<f32>],
    tw32: &[Complex<f32>; 24],
    twiddles_fwd: &[Complex<f32>],
) {
    let ip = input.as_ptr();
    let tw_ptr = tw32.as_ptr().cast::<f32>();
    let tw_r_ptr = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr().cast::<f32>();

    unsafe {
        // Pass 1 half 0 (`col = 0..4`): 4x4 transposed -> t[0..4]
        let a0 = vld2q_f32(ip);
        let a1 = vld2q_f32(ip.add(16));
        let a2 = vld2q_f32(ip.add(32));
        let a3 = vld2q_f32(ip.add(48));
        let mut ya = bfly4_f32x4(a0.0, a0.1, a1.0, a1.1, a2.0, a2.1, a3.0, a3.1, false);

        let wa1 = vld2q_f32(tw_ptr);
        let wa2 = vld2q_f32(tw_ptr.add(16));
        let wa3 = vld2q_f32(tw_ptr.add(32));
        ya[1] = cmul_dir_f32x4(ya[1].0, ya[1].1, wa1.0, wa1.1, false);
        ya[2] = cmul_dir_f32x4(ya[2].0, ya[2].1, wa2.0, wa2.1, false);
        ya[3] = cmul_dir_f32x4(ya[3].0, ya[3].1, wa3.0, wa3.1, false);

        let tra = transpose_4x4_f32(ya[0].0, ya[1].0, ya[2].0, ya[3].0);
        let tia = transpose_4x4_f32(ya[0].1, ya[1].1, ya[2].1, ya[3].1);

        // Pass 1 half 1 (`col = 4..8`): 4x4 transposed -> t[4..8]
        let b0 = vld2q_f32(ip.add(8));
        let b1 = vld2q_f32(ip.add(24));
        let b2 = vld2q_f32(ip.add(40));
        let b3 = vld2q_f32(ip.add(56));
        let mut yb = bfly4_f32x4(b0.0, b0.1, b1.0, b1.1, b2.0, b2.1, b3.0, b3.1, false);

        let wb1 = vld2q_f32(tw_ptr.add(8));
        let wb2 = vld2q_f32(tw_ptr.add(24));
        let wb3 = vld2q_f32(tw_ptr.add(40));
        yb[1] = cmul_dir_f32x4(yb[1].0, yb[1].1, wb1.0, wb1.1, false);
        yb[2] = cmul_dir_f32x4(yb[2].0, yb[2].1, wb2.0, wb2.1, false);
        yb[3] = cmul_dir_f32x4(yb[3].0, yb[3].1, wb3.0, wb3.1, false);

        let trb = transpose_4x4_f32(yb[0].0, yb[1].0, yb[2].0, yb[3].0);
        let tib = transpose_4x4_f32(yb[0].1, yb[1].1, yb[2].1, yb[3].1);

        // Pass 2: single 4-wide vertical radix-8 -> `z[0..8]` ALL in registers!
        let z = bfly8_f32x4(
            [
                (tra[0], tia[0]),
                (tra[1], tia[1]),
                (tra[2], tia[2]),
                (tra[3], tia[3]),
                (trb[0], tib[0]),
                (trb[1], tib[1]),
                (trb[2], tib[2]),
                (trb[3], tib[3]),
            ],
            false,
        );

        // Fused in-register RFFT unpack straight to `output[0..=32]`!
        let z0_re = vgetq_lane_f32::<0>(z[0].0);
        let z0_im = vgetq_lane_f32::<0>(z[0].1);
        output[0] = Complex::new(z0_re + z0_im, 0.0);
        output[32] = Complex::new(z0_re - z0_im, 0.0);

        let half_v = vdupq_n_f32(0.5);

        for p in 0..4usize {
            let k = 4 * p + 1;
            let mk_lo = 32 - (k + 3);
            let ar = vextq_f32::<1>(z[p].0, z[p + 1].0);
            let ai = vextq_f32::<1>(z[p].1, z[p + 1].1);
            let br = rev_f32x4(z[7 - p].0);
            let bi = rev_f32x4(z[7 - p].1);
            let w = vld2q_f32(tw_r_ptr.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_unpack_pair_f32x4(ar, ai, br, bi, w.0, w.1, half_v);

            vst2q_f32(op.add(2 * k), float32x4x2_t(kr, ki));
            vst2q_f32(
                op.add(2 * mk_lo),
                float32x4x2_t(rev_f32x4(mkr), rev_f32x4(mki)),
            );
        }
    }
}

#[inline]
pub(crate) fn try_irfft_inverse_64<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw32: &[Complex<F>; 24],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    assert!(spectrum.len() >= 33 && output.len() >= 64 && twiddles_fwd.len() >= 32);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 33);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), 64);
            let tw = &*(tw32.as_ptr().cast::<[Complex<f64>; 24]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 32);
            if let Some(s) = scale {
                irfft_inverse_64_f64::<true>(spec, out, tw, tw_r, s.to_f64());
            } else {
                irfft_inverse_64_f64::<false>(spec, out, tw, tw_r, 1.0);
            }
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 33);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), 64);
            let tw = &*(tw32.as_ptr().cast::<[Complex<f32>; 24]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 32);
            if let Some(s) = scale {
                irfft_inverse_64_f32::<true>(spec, out, tw, tw_r, s.to_f64() as f32);
            } else {
                irfft_inverse_64_f32::<false>(spec, out, tw, tw_r, 1.0);
            }
        }
        return true;
    }

    false
}

fn irfft_inverse_64_f64<const SCALED: bool>(
    spectrum: &[Complex<f64>],
    output: &mut [f64],
    tw32: &[Complex<f64>; 24],
    twiddles_fwd: &[Complex<f64>],
    scale: f64,
) {
    let mut z_re = [MaybeUninit::<f64>::uninit(); 32];
    let mut z_im = [MaybeUninit::<f64>::uninit(); 32];
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 32];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 32];

    let tw_ptr = tw32.as_ptr().cast::<f64>();
    let zr = z_re.as_mut_ptr().cast::<f64>();
    let zi = z_im.as_mut_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    unsafe {
        rfft_pack_aos_to_soa_f64::<32, SCALED>(spectrum, twiddles_fwd, zr, zi, scale);

        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let s0r = vld1q_f64(zr.add(col));
            let s0i = vld1q_f64(zi.add(col));
            let s1r = vld1q_f64(zr.add(8 + col));
            let s1i = vld1q_f64(zi.add(8 + col));
            let s2r = vld1q_f64(zr.add(16 + col));
            let s2i = vld1q_f64(zi.add(16 + col));
            let s3r = vld1q_f64(zr.add(24 + col));
            let s3i = vld1q_f64(zi.add(24 + col));

            let mut y = bfly4_f64x2(s0r, s0i, s1r, s1i, s2r, s2i, s3r, s3i, true);

            let w1 = vld2q_f64(tw_ptr.add(2 * col));
            let w2 = vld2q_f64(tw_ptr.add(2 * (8 + col)));
            let w3 = vld2q_f64(tw_ptr.add(2 * (16 + col)));
            y[1] = cmul_dir_f64x2(y[1].0, y[1].1, w1.0, w1.1, true);
            y[2] = cmul_dir_f64x2(y[2].0, y[2].1, w2.0, w2.1, true);
            y[3] = cmul_dir_f64x2(y[3].0, y[3].1, w3.0, w3.1, true);

            let off0 = 4 * col;
            let off1 = 4 * (col + 1);
            vst1q_f64(tr.add(off0), vtrn1q_f64(y[0].0, y[1].0));
            vst1q_f64(ti.add(off0), vtrn1q_f64(y[0].1, y[1].1));
            vst1q_f64(tr.add(off0 + 2), vtrn1q_f64(y[2].0, y[3].0));
            vst1q_f64(ti.add(off0 + 2), vtrn1q_f64(y[2].1, y[3].1));

            vst1q_f64(tr.add(off1), vtrn2q_f64(y[0].0, y[1].0));
            vst1q_f64(ti.add(off1), vtrn2q_f64(y[0].1, y[1].1));
            vst1q_f64(tr.add(off1 + 2), vtrn2q_f64(y[2].0, y[3].0));
            vst1q_f64(ti.add(off1 + 2), vtrn2q_f64(y[2].1, y[3].1));
        }

        let zero = vdupq_n_f64(0.0);
        for k_pair in 0..2usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 4 * n2 + k_off;
                *slot = (vld1q_f64(tr.add(off)), vld1q_f64(ti.add(off)));
            }

            let out = bfly8_f64x2(x, true);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f64(op.add(2 * (4 * k2 + k_off)), float64x2x2_t(or, oi));
            }
        }
    }
}

/// Zero-stack-buffer fused NEON `f32` 64-point IRFFT (pack + 32-pt IFFT 100% in registers!).
fn irfft_inverse_64_f32<const SCALED: bool>(
    spectrum: &[Complex<f32>],
    output: &mut [f32],
    tw32: &[Complex<f32>; 24],
    twiddles_fwd: &[Complex<f32>],
    scale: f32,
) {
    let sp = spectrum.as_ptr().cast::<f32>();
    let tw_ptr = tw32.as_ptr().cast::<f32>();
    let tw_r_ptr = twiddles_fwd.as_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    let dc = spectrum[0].re;
    let nyq = spectrum[32].re;
    let (z0r, z0i) = if SCALED {
        ((dc + nyq) * scale, (dc - nyq) * scale)
    } else {
        (dc + nyq, dc - nyq)
    };

    unsafe {
        let sv = vdupq_n_f32(scale);
        let zero = vdupq_n_f32(0.0);
        let mut k_arr = [(zero, zero); 4];
        let mut z = [(zero, zero); 8];

        for p in 0..4usize {
            let k = 4 * p + 1;
            let mk_lo = 32 - (k + 3);
            let a = vld2q_f32(sp.add(2 * k));
            let b = vld2q_f32(sp.add(2 * mk_lo));
            let w = vld2q_f32(tw_r_ptr.add(2 * k));

            let (kr, ki, mkr, mki) = rfft_pack_pair_f32x4::<SCALED>(
                a.0,
                a.1,
                rev_f32x4(b.0),
                rev_f32x4(b.1),
                w.0,
                w.1,
                sv,
            );

            k_arr[p] = (kr, ki);
            z[7 - p] = (rev_f32x4(mkr), rev_f32x4(mki));
        }

        z[0] = (
            vextq_f32::<3>(vdupq_n_f32(z0r), k_arr[0].0),
            vextq_f32::<3>(vdupq_n_f32(z0i), k_arr[0].1),
        );
        z[1] = (
            vextq_f32::<3>(k_arr[0].0, k_arr[1].0),
            vextq_f32::<3>(k_arr[0].1, k_arr[1].1),
        );
        z[2] = (
            vextq_f32::<3>(k_arr[1].0, k_arr[2].0),
            vextq_f32::<3>(k_arr[1].1, k_arr[2].1),
        );
        z[3] = (
            vextq_f32::<3>(k_arr[2].0, k_arr[3].0),
            vextq_f32::<3>(k_arr[2].1, k_arr[3].1),
        );

        // Pass 1 half 0 (`col = 0..4`): rows z[0], z[2], z[4], z[6]
        let mut ya = bfly4_f32x4(
            z[0].0, z[0].1, z[2].0, z[2].1, z[4].0, z[4].1, z[6].0, z[6].1, true,
        );
        let wa1 = vld2q_f32(tw_ptr);
        let wa2 = vld2q_f32(tw_ptr.add(16));
        let wa3 = vld2q_f32(tw_ptr.add(32));
        ya[1] = cmul_dir_f32x4(ya[1].0, ya[1].1, wa1.0, wa1.1, true);
        ya[2] = cmul_dir_f32x4(ya[2].0, ya[2].1, wa2.0, wa2.1, true);
        ya[3] = cmul_dir_f32x4(ya[3].0, ya[3].1, wa3.0, wa3.1, true);

        let tra = transpose_4x4_f32(ya[0].0, ya[1].0, ya[2].0, ya[3].0);
        let tia = transpose_4x4_f32(ya[0].1, ya[1].1, ya[2].1, ya[3].1);

        // Pass 1 half 1 (`col = 4..8`): rows z[1], z[3], z[5], z[7]
        let mut yb = bfly4_f32x4(
            z[1].0, z[1].1, z[3].0, z[3].1, z[5].0, z[5].1, z[7].0, z[7].1, true,
        );
        let wb1 = vld2q_f32(tw_ptr.add(8));
        let wb2 = vld2q_f32(tw_ptr.add(24));
        let wb3 = vld2q_f32(tw_ptr.add(40));
        yb[1] = cmul_dir_f32x4(yb[1].0, yb[1].1, wb1.0, wb1.1, true);
        yb[2] = cmul_dir_f32x4(yb[2].0, yb[2].1, wb2.0, wb2.1, true);
        yb[3] = cmul_dir_f32x4(yb[3].0, yb[3].1, wb3.0, wb3.1, true);

        let trb = transpose_4x4_f32(yb[0].0, yb[1].0, yb[2].0, yb[3].0);
        let tib = transpose_4x4_f32(yb[0].1, yb[1].1, yb[2].1, yb[3].1);

        // Pass 2: single 4-wide vertical radix-8 -> store straight to `output`
        let out = bfly8_f32x4(
            [
                (tra[0], tia[0]),
                (tra[1], tia[1]),
                (tra[2], tia[2]),
                (tra[3], tia[3]),
                (trb[0], tib[0]),
                (trb[1], tib[1]),
                (trb[2], tib[2]),
                (trb[3], tib[3]),
            ],
            true,
        );

        for (k2, &(or, oi)) in out.iter().enumerate() {
            vst2q_f32(op.add(8 * k2), float32x4x2_t(or, oi));
        }
    }
}

// ---- N = 128 (HALF = 64) ----

#[inline]
pub(crate) fn try_rfft_forward_128<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    assert!(input.len() >= 128 && output.len() >= 65 && twiddles_fwd.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), 128);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 65);
            let tw = &*(tw64.as_ptr().cast::<[Complex<f64>; 56]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 64);
            rfft_forward_128_f64(inp, out, tw, tw_r);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), 128);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 65);
            let tw = &*(tw64.as_ptr().cast::<[Complex<f32>; 56]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 64);
            rfft_forward_128_f32(inp, out, tw, tw_r);
        }
        return true;
    }

    false
}

fn rfft_forward_128_f64(
    input: &[f64],
    output: &mut [Complex<f64>],
    tw64: &[Complex<f64>; 56],
    twiddles_fwd: &[Complex<f64>],
) {
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 64];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 64];
    let ip = input.as_ptr();
    let tw_ptr = tw64.as_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();

    unsafe {
        let zero = vdupq_n_f64(0.0);

        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(ip.add(2 * (8 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f64x2(x, false);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, false);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1, y[k0 + 1].1));
                vst1q_f64(tr.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].1, y[k0 + 1].1));
            }
        }

        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f64(tr.add(off)), vld1q_f64(ti.add(off)));
            }

            let out = bfly8_f64x2(x, false);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                let off = 8 * k2 + k_off;
                vst1q_f64(tr.add(off), or);
                vst1q_f64(ti.add(off), oi);
            }
        }

        rfft_unpack_soa_to_aos_f64::<64>(tr, ti, twiddles_fwd, output);
    }
}

fn rfft_forward_128_f32(
    input: &[f32],
    output: &mut [Complex<f32>],
    tw64: &[Complex<f32>; 56],
    twiddles_fwd: &[Complex<f32>],
) {
    let mut tmp_re = [MaybeUninit::<f32>::uninit(); 64];
    let mut tmp_im = [MaybeUninit::<f32>::uninit(); 64];
    let ip = input.as_ptr();
    let tw_ptr = tw64.as_ptr().cast::<f32>();
    let tr = tmp_re.as_mut_ptr().cast::<f32>();
    let ti = tmp_im.as_mut_ptr().cast::<f32>();

    unsafe {
        let zero = vdupq_n_f32(0.0);

        for half in 0..2usize {
            let col = 4 * half;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(ip.add(2 * (8 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f32x4(x, false);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, false);
            }

            let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
            let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
            let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

            for r in 0..4 {
                vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
            }
        }

        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f32(tr.add(off)), vld1q_f32(ti.add(off)));
            }

            let out = bfly8_f32x4(x, false);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                let off = 8 * k2 + k_off;
                vst1q_f32(tr.add(off), or);
                vst1q_f32(ti.add(off), oi);
            }
        }

        rfft_unpack_soa_to_aos_f32::<64>(tr, ti, twiddles_fwd, output);
    }
}

#[inline]
pub(crate) fn try_irfft_inverse_128<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw64: &[Complex<F>; 56],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    assert!(spectrum.len() >= 65 && output.len() >= 128 && twiddles_fwd.len() >= 64);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 65);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), 128);
            let tw = &*(tw64.as_ptr().cast::<[Complex<f64>; 56]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 64);
            if let Some(s) = scale {
                irfft_inverse_128_f64::<true>(spec, out, tw, tw_r, s.to_f64());
            } else {
                irfft_inverse_128_f64::<false>(spec, out, tw, tw_r, 1.0);
            }
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 65);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), 128);
            let tw = &*(tw64.as_ptr().cast::<[Complex<f32>; 56]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 64);
            if let Some(s) = scale {
                irfft_inverse_128_f32::<true>(spec, out, tw, tw_r, s.to_f64() as f32);
            } else {
                irfft_inverse_128_f32::<false>(spec, out, tw, tw_r, 1.0);
            }
        }
        return true;
    }

    false
}

fn irfft_inverse_128_f64<const SCALED: bool>(
    spectrum: &[Complex<f64>],
    output: &mut [f64],
    tw64: &[Complex<f64>; 56],
    twiddles_fwd: &[Complex<f64>],
    scale: f64,
) {
    let mut z_re = [MaybeUninit::<f64>::uninit(); 64];
    let mut z_im = [MaybeUninit::<f64>::uninit(); 64];
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 64];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 64];

    let tw_ptr = tw64.as_ptr().cast::<f64>();
    let zr = z_re.as_mut_ptr().cast::<f64>();
    let zi = z_im.as_mut_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    unsafe {
        rfft_pack_aos_to_soa_f64::<64, SCALED>(spectrum, twiddles_fwd, zr, zi, scale);

        let zero = vdupq_n_f64(0.0);

        for c_pair in 0..4usize {
            let col = 2 * c_pair;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 8 * n1 + col;
                *slot = (vld1q_f64(zr.add(off)), vld1q_f64(zi.add(off)));
            }

            let mut y = bfly8_f64x2(x, true);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, true);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1, y[k0 + 1].1));
                vst1q_f64(tr.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].1, y[k0 + 1].1));
            }
        }

        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f64(tr.add(off)), vld1q_f64(ti.add(off)));
            }

            let out = bfly8_f64x2(x, true);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f64(op.add(2 * (8 * k2 + k_off)), float64x2x2_t(or, oi));
            }
        }
    }
}

fn irfft_inverse_128_f32<const SCALED: bool>(
    spectrum: &[Complex<f32>],
    output: &mut [f32],
    tw64: &[Complex<f32>; 56],
    twiddles_fwd: &[Complex<f32>],
    scale: f32,
) {
    let mut z_re = [MaybeUninit::<f32>::uninit(); 64];
    let mut z_im = [MaybeUninit::<f32>::uninit(); 64];
    let mut tmp_re = [MaybeUninit::<f32>::uninit(); 64];
    let mut tmp_im = [MaybeUninit::<f32>::uninit(); 64];

    let tw_ptr = tw64.as_ptr().cast::<f32>();
    let zr = z_re.as_mut_ptr().cast::<f32>();
    let zi = z_im.as_mut_ptr().cast::<f32>();
    let tr = tmp_re.as_mut_ptr().cast::<f32>();
    let ti = tmp_im.as_mut_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    unsafe {
        rfft_pack_aos_to_soa_f32::<64, SCALED>(spectrum, twiddles_fwd, zr, zi, scale);

        let zero = vdupq_n_f32(0.0);

        for half in 0..2usize {
            let col = 4 * half;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 8 * n1 + col;
                *slot = (vld1q_f32(zr.add(off)), vld1q_f32(zi.add(off)));
            }

            let mut y = bfly8_f32x4(x, true);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 8 + col)));
                *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, true);
            }

            let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
            let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
            let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

            for r in 0..4 {
                vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
            }
        }

        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(zero, zero); 8];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f32(tr.add(off)), vld1q_f32(ti.add(off)));
            }

            let out = bfly8_f32x4(x, true);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f32(op.add(2 * (8 * k2 + k_off)), float32x4x2_t(or, oi));
            }
        }
    }
}

// ---- N = 256 (HALF = 128) ----

#[inline]
pub(crate) fn try_rfft_forward_256<F: Float>(
    input: &[F],
    output: &mut [Complex<F>],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
) -> bool {
    assert!(input.len() >= 256 && output.len() >= 129 && twiddles_fwd.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f64>(), 256);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f64>>(), 129);
            let tw = &*(tw128.as_ptr().cast::<[Complex<f64>; 112]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 128);
            rfft_forward_256_f64(inp, out, tw, tw_r);
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let inp = core::slice::from_raw_parts(input.as_ptr().cast::<f32>(), 256);
            let out =
                core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<f32>>(), 129);
            let tw = &*(tw128.as_ptr().cast::<[Complex<f32>; 112]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 128);
            rfft_forward_256_f32(inp, out, tw, tw_r);
        }
        return true;
    }

    false
}

fn rfft_forward_256_f64(
    input: &[f64],
    output: &mut [Complex<f64>],
    tw128: &[Complex<f64>; 112],
    twiddles_fwd: &[Complex<f64>],
) {
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 128];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 128];
    let ip = input.as_ptr();
    let tw_ptr = tw128.as_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();

    unsafe {
        let zero = vdupq_n_f64(0.0);

        for c_pair in 0..8usize {
            let col = 2 * c_pair;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f64(ip.add(2 * (16 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f64x2(x, false);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, false);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1, y[k0 + 1].1));
                vst1q_f64(tr.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].1, y[k0 + 1].1));
            }
        }

        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f64(tr.add(off)), vld1q_f64(ti.add(off)));
            }

            let out = bfly16_f64x2(x, false);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                let off = 8 * k2 + k_off;
                vst1q_f64(tr.add(off), or);
                vst1q_f64(ti.add(off), oi);
            }
        }

        rfft_unpack_soa_to_aos_f64::<128>(tr, ti, twiddles_fwd, output);
    }
}

fn rfft_forward_256_f32(
    input: &[f32],
    output: &mut [Complex<f32>],
    tw128: &[Complex<f32>; 112],
    twiddles_fwd: &[Complex<f32>],
) {
    let mut tmp_re = [MaybeUninit::<f32>::uninit(); 128];
    let mut tmp_im = [MaybeUninit::<f32>::uninit(); 128];
    let ip = input.as_ptr();
    let tw_ptr = tw128.as_ptr().cast::<f32>();
    let tr = tmp_re.as_mut_ptr().cast::<f32>();
    let ti = tmp_im.as_mut_ptr().cast::<f32>();

    unsafe {
        let zero = vdupq_n_f32(0.0);

        for quarter in 0..4usize {
            let col = 4 * quarter;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let v = vld2q_f32(ip.add(2 * (16 * n1 + col)));
                *slot = (v.0, v.1);
            }

            let mut y = bfly8_f32x4(x, false);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, false);
            }

            let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
            let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
            let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

            for r in 0..4 {
                vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
            }
        }

        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(zero, zero); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f32(tr.add(off)), vld1q_f32(ti.add(off)));
            }

            let out = bfly16_f32x4(x, false);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                let off = 8 * k2 + k_off;
                vst1q_f32(tr.add(off), or);
                vst1q_f32(ti.add(off), oi);
            }
        }

        rfft_unpack_soa_to_aos_f32::<128>(tr, ti, twiddles_fwd, output);
    }
}

#[inline]
pub(crate) fn try_irfft_inverse_256<F: Float>(
    spectrum: &[Complex<F>],
    output: &mut [F],
    tw128: &[Complex<F>; 112],
    twiddles_fwd: &[Complex<F>],
    scale: Option<F>,
) -> bool {
    assert!(spectrum.len() >= 129 && output.len() >= 256 && twiddles_fwd.len() >= 128);

    if TypeId::of::<F>() == TypeId::of::<f64>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f64>>(), 129);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f64>(), 256);
            let tw = &*(tw128.as_ptr().cast::<[Complex<f64>; 112]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f64>>(), 128);
            if let Some(s) = scale {
                irfft_inverse_256_f64::<true>(spec, out, tw, tw_r, s.to_f64());
            } else {
                irfft_inverse_256_f64::<false>(spec, out, tw, tw_r, 1.0);
            }
        }
        return true;
    }

    if TypeId::of::<F>() == TypeId::of::<f32>() {
        unsafe {
            let spec = core::slice::from_raw_parts(spectrum.as_ptr().cast::<Complex<f32>>(), 129);
            let out = core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<f32>(), 256);
            let tw = &*(tw128.as_ptr().cast::<[Complex<f32>; 112]>());
            let tw_r =
                core::slice::from_raw_parts(twiddles_fwd.as_ptr().cast::<Complex<f32>>(), 128);
            if let Some(s) = scale {
                irfft_inverse_256_f32::<true>(spec, out, tw, tw_r, s.to_f64() as f32);
            } else {
                irfft_inverse_256_f32::<false>(spec, out, tw, tw_r, 1.0);
            }
        }
        return true;
    }

    false
}

fn irfft_inverse_256_f64<const SCALED: bool>(
    spectrum: &[Complex<f64>],
    output: &mut [f64],
    tw128: &[Complex<f64>; 112],
    twiddles_fwd: &[Complex<f64>],
    scale: f64,
) {
    let mut z_re = [MaybeUninit::<f64>::uninit(); 128];
    let mut z_im = [MaybeUninit::<f64>::uninit(); 128];
    let mut tmp_re = [MaybeUninit::<f64>::uninit(); 128];
    let mut tmp_im = [MaybeUninit::<f64>::uninit(); 128];

    let tw_ptr = tw128.as_ptr().cast::<f64>();
    let zr = z_re.as_mut_ptr().cast::<f64>();
    let zi = z_im.as_mut_ptr().cast::<f64>();
    let tr = tmp_re.as_mut_ptr().cast::<f64>();
    let ti = tmp_im.as_mut_ptr().cast::<f64>();
    let op = output.as_mut_ptr();

    unsafe {
        rfft_pack_aos_to_soa_f64::<128, SCALED>(spectrum, twiddles_fwd, zr, zi, scale);

        let zero = vdupq_n_f64(0.0);

        for c_pair in 0..8usize {
            let col = 2 * c_pair;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 16 * n1 + col;
                *slot = (vld1q_f64(zr.add(off)), vld1q_f64(zi.add(off)));
            }

            let mut y = bfly8_f64x2(x, true);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f64(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_dir_f64x2(slot.0, slot.1, w.0, w.1, true);
            }

            for k_pair in 0..4usize {
                let k0 = 2 * k_pair;
                vst1q_f64(tr.add(8 * col + k0), vtrn1q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * col + k0), vtrn1q_f64(y[k0].1, y[k0 + 1].1));
                vst1q_f64(tr.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].0, y[k0 + 1].0));
                vst1q_f64(ti.add(8 * (col + 1) + k0), vtrn2q_f64(y[k0].1, y[k0 + 1].1));
            }
        }

        for k_pair in 0..4usize {
            let k_off = 2 * k_pair;
            let mut x = [(zero, zero); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f64(tr.add(off)), vld1q_f64(ti.add(off)));
            }

            let out = bfly16_f64x2(x, true);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f64(op.add(2 * (8 * k2 + k_off)), float64x2x2_t(or, oi));
            }
        }
    }
}

fn irfft_inverse_256_f32<const SCALED: bool>(
    spectrum: &[Complex<f32>],
    output: &mut [f32],
    tw128: &[Complex<f32>; 112],
    twiddles_fwd: &[Complex<f32>],
    scale: f32,
) {
    let mut z_re = [MaybeUninit::<f32>::uninit(); 128];
    let mut z_im = [MaybeUninit::<f32>::uninit(); 128];
    let mut tmp_re = [MaybeUninit::<f32>::uninit(); 128];
    let mut tmp_im = [MaybeUninit::<f32>::uninit(); 128];

    let tw_ptr = tw128.as_ptr().cast::<f32>();
    let zr = z_re.as_mut_ptr().cast::<f32>();
    let zi = z_im.as_mut_ptr().cast::<f32>();
    let tr = tmp_re.as_mut_ptr().cast::<f32>();
    let ti = tmp_im.as_mut_ptr().cast::<f32>();
    let op = output.as_mut_ptr();

    unsafe {
        rfft_pack_aos_to_soa_f32::<128, SCALED>(spectrum, twiddles_fwd, zr, zi, scale);

        let zero = vdupq_n_f32(0.0);

        for quarter in 0..4usize {
            let col = 4 * quarter;
            let mut x = [(zero, zero); 8];

            for (n1, slot) in x.iter_mut().enumerate() {
                let off = 16 * n1 + col;
                *slot = (vld1q_f32(zr.add(off)), vld1q_f32(zi.add(off)));
            }

            let mut y = bfly8_f32x4(x, true);

            for (k1, slot) in y.iter_mut().enumerate().skip(1) {
                let w = vld2q_f32(tw_ptr.add(2 * ((k1 - 1) * 16 + col)));
                *slot = cmul_dir_f32x4(slot.0, slot.1, w.0, w.1, true);
            }

            let tr0 = transpose_4x4_f32(y[0].0, y[1].0, y[2].0, y[3].0);
            let ti0 = transpose_4x4_f32(y[0].1, y[1].1, y[2].1, y[3].1);
            let tr1 = transpose_4x4_f32(y[4].0, y[5].0, y[6].0, y[7].0);
            let ti1 = transpose_4x4_f32(y[4].1, y[5].1, y[6].1, y[7].1);

            for r in 0..4 {
                vst1q_f32(tr.add(8 * (col + r)), tr0[r]);
                vst1q_f32(ti.add(8 * (col + r)), ti0[r]);
                vst1q_f32(tr.add(8 * (col + r) + 4), tr1[r]);
                vst1q_f32(ti.add(8 * (col + r) + 4), ti1[r]);
            }
        }

        for half in 0..2usize {
            let k_off = 4 * half;
            let mut x = [(zero, zero); 16];

            for (n2, slot) in x.iter_mut().enumerate() {
                let off = 8 * n2 + k_off;
                *slot = (vld1q_f32(tr.add(off)), vld1q_f32(ti.add(off)));
            }

            let out = bfly16_f32x4(x, true);

            for (k2, &(or, oi)) in out.iter().enumerate() {
                vst2q_f32(op.add(2 * (8 * k2 + k_off)), float32x4x2_t(or, oi));
            }
        }
    }
}
