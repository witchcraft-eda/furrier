use core::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;
use dyn_stack::MemStack;

use crate::Direction;
use crate::kernels::{self, as_uninit_slice_mut, assume_init_slice_mut};
use crate::plan2d::{
    padded_trans_stride, streaming_store_fence, transpose_complex_strided_from_uninit,
    transpose_complex_strided_from_uninit_streaming, transpose_complex_strided_uninit,
    transpose_complex_strided_uninit_to_uninit, transpose_real_strided_from_uninit,
    transpose_real_strided_uninit, transpose_real_strided_uninit_to_uninit,
};

use super::cache::{
    dif_padded_stride, dif_padded_stride_real, four_step_aos_panel_width,
    four_step_split_panel_width, padded_real_stride, should_use_streaming_stores,
    vertical_s_stride,
};
use super::factor::split_plane_len;
use super::{
    BluesteinData, DifSplitData, FourStepData, RaderData, Radix, StockhamStage,
    VerticalFourStepData,
};

#[inline]
fn run_stage<F: Float>(
    stage: &StockhamStage<F>,
    src: &[Complex<F>],
    dst: &mut [MaybeUninit<Complex<F>>],
    inverse: bool,
) {
    let tw = &stage.twiddles;

    match stage.radix {
        Radix::R2 => kernels::stage_radix2(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R3 => kernels::stage_radix3(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R4 => kernels::stage_radix4(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R5 => kernels::stage_radix5(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R7 => kernels::stage_radix7(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R8 => kernels::stage_radix8(src, dst, stage.m, stage.q, tw, inverse),
        Radix::R16 => kernels::stage_radix16(src, dst, stage.m, stage.q, tw, inverse),
    }
}

pub(super) fn run_rader_out_of_place<F: Float>(
    r: &RaderData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let m = r.in_perm.len();
    let x0 = input[0];
    let mut sum = x0;

    let (mut a, rest) = stack.make_with(m, |q| {
        let v = input[r.in_perm[q]];
        sum += v;
        v
    });

    r.inner.process_unchecked(&mut a, Direction::Forward, rest);

    let kernel = if inverse {
        &r.kernel_inv
    } else {
        &r.kernel_fwd
    };
    kernels::cmul_slice_dir(&mut a, kernel, false);

    r.inner.process_unchecked(&mut a, Direction::Inverse, rest);

    output[0] = sum;
    for (r_idx, &val) in a.iter().enumerate() {
        output[r.out_perm[r_idx]] = x0 + val;
    }
}

pub(super) fn run_rader_in_place<F: Float>(
    r: &RaderData<F>,
    buffer: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let m = r.in_perm.len();
    let x0 = buffer[0];
    let mut sum = x0;

    let (mut a, rest) = stack.make_with(m, |q| {
        let v = buffer[r.in_perm[q]];
        sum += v;
        v
    });

    r.inner.process_unchecked(&mut a, Direction::Forward, rest);

    let kernel = if inverse {
        &r.kernel_inv
    } else {
        &r.kernel_fwd
    };
    kernels::cmul_slice_dir(&mut a, kernel, false);

    r.inner.process_unchecked(&mut a, Direction::Inverse, rest);

    buffer[0] = sum;
    for (r_idx, &val) in a.iter().enumerate() {
        buffer[r.out_perm[r_idx]] = x0 + val;
    }
}

pub(super) fn run_bluestein_out_of_place<F: Float>(
    b: &BluesteinData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let len = b.chirp.len();
    let (padded_uninit, rest) = stack.make_uninit::<Complex<F>>(b.fft_len);
    let zero = Complex::new(F::ZERO, F::ZERO);

    if inverse {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(input.iter()) {
            dst.write(src.conj());
        }
    } else {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(input.iter()) {
            dst.write(src);
        }
    }

    for dst in &mut padded_uninit[len..] {
        dst.write(zero);
    }

    // SAFETY: every element of `padded_uninit` was initialized above.
    let padded = unsafe { assume_init_slice_mut(padded_uninit) };
    kernels::cmul_slice_dir(&mut padded[..len], &b.chirp, false);
    b.inner.process_unchecked(padded, Direction::Forward, rest);
    kernels::cmul_slice_dir(padded, &b.kernel_fft_scaled, false);
    b.inner.process_unchecked(padded, Direction::Inverse, rest);

    output.copy_from_slice(&padded[..len]);
    kernels::cmul_slice_dir(output, &b.chirp, false);
    if inverse {
        for dst in output.iter_mut() {
            dst.im = -dst.im;
        }
    }
}

pub(super) fn run_bluestein_in_place<F: Float>(
    b: &BluesteinData<F>,
    buffer: &mut [Complex<F>],
    inverse: bool,
    stack: &mut MemStack,
) {
    let len = b.chirp.len();
    let (padded_uninit, rest) = stack.make_uninit::<Complex<F>>(b.fft_len);
    let zero = Complex::new(F::ZERO, F::ZERO);

    if inverse {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(buffer.iter()) {
            dst.write(src.conj());
        }
    } else {
        for (dst, &src) in padded_uninit[..len].iter_mut().zip(buffer.iter()) {
            dst.write(src);
        }
    }

    for dst in &mut padded_uninit[len..] {
        dst.write(zero);
    }

    // SAFETY: every element of `padded_uninit` was initialized above.
    let padded = unsafe { assume_init_slice_mut(padded_uninit) };
    kernels::cmul_slice_dir(&mut padded[..len], &b.chirp, false);
    b.inner.process_unchecked(padded, Direction::Forward, rest);
    kernels::cmul_slice_dir(padded, &b.kernel_fft_scaled, false);
    b.inner.process_unchecked(padded, Direction::Inverse, rest);

    buffer.copy_from_slice(&padded[..len]);
    kernels::cmul_slice_dir(buffer, &b.chirp, false);
    if inverse {
        for dst in buffer.iter_mut() {
            dst.im = -dst.im;
        }
    }
}

/// Execute a cache-blocked DIF radix-4/radix-8 split in place (`buffer -> scratch -> buffer`).
pub(super) fn run_dif_split_in_place<F: Float>(
    d: &DifSplitData<F>,
    buffer: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride(m);
    let inverse = direction == Direction::Inverse;
    let (scratch_uninit, rest) = stack.make_uninit::<Complex<F>>(d.radix * stride);

    match d.radix {
        4 => kernels::dif_split_radix4(buffer, scratch_uninit, m, stride, &d.twiddles, inverse),
        8 => kernels::dif_split_radix8(buffer, scratch_uninit, m, stride, &d.twiddles, inverse),
        _ => unreachable!(),
    }

    run_dif_split_sub_and_interleave(
        d,
        scratch_uninit,
        stride,
        buffer,
        DifInterleaveOpts {
            direction,
            scale,
            streaming: false,
        },
        rest,
    );
}

/// Execute a cache-blocked DIF radix-4/radix-8 split out of place (`input -> scratch -> output`).
pub(super) fn run_dif_split_out_of_place<F: Float>(
    d: &DifSplitData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride(m);
    let inverse = direction == Direction::Inverse;
    let (scratch_uninit, rest) = stack.make_uninit::<Complex<F>>(d.radix * stride);

    match d.radix {
        4 => kernels::dif_split_radix4(input, scratch_uninit, m, stride, &d.twiddles, inverse),
        8 => kernels::dif_split_radix8(input, scratch_uninit, m, stride, &d.twiddles, inverse),
        _ => unreachable!(),
    }

    let streaming = should_use_streaming_stores::<F>(d.radix * m);
    run_dif_split_sub_and_interleave(
        d,
        scratch_uninit,
        stride,
        output,
        DifInterleaveOpts {
            direction,
            scale,
            streaming,
        },
        rest,
    );
}

/// Execute a forward `DifSplit` half-length C2C FFT fused with even-length RFFT spectrum unpack
/// directly into `output[0..=half]`, avoiding an intermediate full-spectrum write/read pass.
pub(super) fn run_dif_split_rfft_forward_even<F: Float>(
    d: &DifSplitData<F>,
    packed_input: &[Complex<F>],
    twiddles_fwd: &[Complex<F>],
    output: &mut [Complex<F>],
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride(m);
    let (scratch_uninit, rest) = stack.make_uninit::<Complex<F>>(d.radix * stride);

    match d.radix {
        4 => kernels::dif_split_radix4(packed_input, scratch_uninit, m, stride, &d.twiddles, false),
        8 => kernels::dif_split_radix8(packed_input, scratch_uninit, m, stride, &d.twiddles, false),
        _ => unreachable!(),
    }

    for p in 0..d.radix {
        // SAFETY: Step 1 initialized `scratch_uninit[p * stride .. p * stride + m]`.
        let row = unsafe { assume_init_slice_mut(&mut scratch_uninit[p * stride..p * stride + m]) };
        d.sub.process_unchecked(row, Direction::Forward, rest);
    }

    // SAFETY: `scratch_uninit[p * stride + q]` for `p in 0..d.radix, q < m` was initialized above.
    if unsafe {
        kernels::try_dif_split_interleave_rfft_unpack(
            scratch_uninit,
            stride,
            d.radix,
            m,
            twiddles_fwd,
            output,
        )
    } {
        return;
    }

    let half = d.radix * m;

    // SAFETY: `scratch_uninit[p * stride + q]` for `p in 0..d.radix, q < m` was initialized above.
    unsafe {
        transpose_complex_strided_from_uninit(
            scratch_uninit,
            stride,
            &mut output[..half],
            d.radix,
            d.radix,
            m,
        );
    }

    kernels::rfft_unpack_even_in_place(output, twiddles_fwd);
}

#[derive(Clone, Copy)]
struct DifInterleaveOpts<F: Float> {
    direction: Direction,
    scale: Option<F>,
    streaming: bool,
}

fn run_dif_split_sub_and_interleave<F: Float>(
    d: &DifSplitData<F>,
    scratch_uninit: &mut [MaybeUninit<Complex<F>>],
    stride: usize,
    output: &mut [Complex<F>],
    opts: DifInterleaveOpts<F>,
    rest: &mut MemStack,
) {
    let m = d.m;

    for p in 0..d.radix {
        // SAFETY: Step 1 initialized `scratch_uninit[p * stride .. p * stride + m]`.
        let row = unsafe { assume_init_slice_mut(&mut scratch_uninit[p * stride..p * stride + m]) };
        d.sub
            .process_scaled_unchecked(row, opts.direction, opts.scale, rest);
    }

    // SAFETY: `scratch_uninit[p * stride + q]` for `p in 0..d.radix, q < m` was initialized above.
    unsafe {
        if opts.streaming {
            transpose_complex_strided_from_uninit_streaming(
                scratch_uninit,
                stride,
                output,
                d.radix,
                d.radix,
                m,
            );
            streaming_store_fence();
        } else {
            transpose_complex_strided_from_uninit(
                scratch_uninit,
                stride,
                output,
                d.radix,
                d.radix,
                m,
            );
        }
    }
}

#[inline]
pub(super) fn run_split_small_fft<F: Float>(
    n: usize,
    re: &mut [F],
    im: &mut [F],
    tw: &[Complex<F>],
    inverse: bool,
) {
    match n {
        16 => kernels::split::fft_16(re, im, inverse),
        32 => {
            let tw_arr: &[Complex<F>; 24] = tw.try_into().expect("32-point twiddle table");
            kernels::split::fft_32(re, im, tw_arr, inverse);
        }
        64 => {
            let tw_arr: &[Complex<F>; 56] = tw.try_into().expect("64-point twiddle table");
            kernels::split::fft_64(re, im, tw_arr, inverse);
        }
        128 => {
            let tw_arr: &[Complex<F>; 112] = tw.try_into().expect("128-point twiddle table");
            kernels::split::fft_128(re, im, tw_arr, inverse);
        }
        _ => unreachable!(),
    }
}

pub(super) fn run_vertical_four_step_aos_in_place<F: Float>(
    v: &VerticalFourStepData<F>,
    buf: &mut [Complex<F>],
    inverse: bool,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    if v.n1 == 16 && v.n2 == 16 && kernels::sme2::try_fft_256_fused(None, buf, inverse, scale) {
        return;
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if v.n1 == 16
        && v.n2 == 16
        && kernels::avx512_aos::try_fft_256(
            None,
            buf,
            &v.tw_inter_soa[..256],
            &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + 256],
            inverse,
            scale,
        )
    {
        return;
    }

    let s_stride = vertical_s_stride::<F>(v.n2);
    let elems = v.n1 * s_stride;
    let plane = split_plane_len(elems);
    let len = v.n1 * v.n2;

    let (scr_re_pad, rest) = stack.make_uninit::<F>(plane);
    let scr_re = &mut scr_re_pad[..elems];
    let (scr_im, _) = rest.make_uninit::<F>(elems);

    if kernels::try_vertical_four_step_aos_in_place(
        buf,
        scr_re,
        scr_im,
        v.n1,
        v.n2,
        s_stride,
        &v.tw1,
        &v.tw2,
        &v.tw_inter_soa[..len],
        &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + len],
        inverse,
        scale,
    ) {
        return;
    }

    run_vertical_four_step_portable_aos(v, buf, scr_re, scr_im, s_stride, inverse, scale);
}

pub(super) fn run_vertical_four_step_aos_out_of_place<F: Float>(
    v: &VerticalFourStepData<F>,
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    if v.n1 == 16
        && v.n2 == 16
        && kernels::sme2::try_fft_256_fused(Some(input), output, inverse, scale)
    {
        return;
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if v.n1 == 16
        && v.n2 == 16
        && kernels::avx512_aos::try_fft_256(
            Some(input),
            output,
            &v.tw_inter_soa[..256],
            &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + 256],
            inverse,
            scale,
        )
    {
        return;
    }

    let s_stride = vertical_s_stride::<F>(v.n2);
    let elems = v.n1 * s_stride;
    let plane = split_plane_len(elems);
    let len = v.n1 * v.n2;

    let (scr_re_pad, rest) = stack.make_uninit::<F>(plane);
    let scr_re = &mut scr_re_pad[..elems];
    let (scr_im, _) = rest.make_uninit::<F>(elems);

    if kernels::try_vertical_four_step_aos_out_of_place(
        input,
        output,
        scr_re,
        scr_im,
        v.n1,
        v.n2,
        s_stride,
        &v.tw1,
        &v.tw2,
        &v.tw_inter_soa[..len],
        &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + len],
        inverse,
        scale,
    ) {
        return;
    }

    output.copy_from_slice(input);
    run_vertical_four_step_portable_aos(v, output, scr_re, scr_im, s_stride, inverse, scale);
}

pub(super) fn run_vertical_four_step_split_in_place<F: Float>(
    v: &VerticalFourStepData<F>,
    re: &mut [F],
    im: &mut [F],
    inverse: bool,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let s_stride = vertical_s_stride::<F>(v.n2);
    let elems = v.n1 * s_stride;
    let plane = split_plane_len(elems);
    let len = v.n1 * v.n2;

    let (scr_re_pad, rest) = stack.make_uninit::<F>(plane);
    let scr_re = &mut scr_re_pad[..elems];
    let (scr_im, _) = rest.make_uninit::<F>(elems);

    if kernels::try_vertical_four_step_split_in_place(
        re,
        im,
        scr_re,
        scr_im,
        v.n1,
        v.n2,
        s_stride,
        &v.tw1,
        &v.tw2,
        &v.tw_inter_soa[..len],
        &v.tw_inter_soa[v.tw_inter_im_off..v.tw_inter_im_off + len],
        inverse,
        scale,
    ) {
        return;
    }

    run_vertical_four_step_portable_split(
        v,
        re,
        im,
        kernels::split::SplitDstUninit {
            re: scr_re,
            im: scr_im,
        },
        VerticalSplitOpts {
            s_stride,
            inverse,
            scale,
        },
    );
}

fn run_vertical_four_step_portable_aos<F: Float>(
    v: &VerticalFourStepData<F>,
    buf: &mut [Complex<F>],
    scr_re: &mut [MaybeUninit<F>],
    scr_im: &mut [MaybeUninit<F>],
    s_stride: usize,
    inverse: bool,
    scale: Option<F>,
) {
    let (n1, n2) = (v.n1, v.n2);
    let im_off = v.tw_inter_im_off;
    let mut col_re = [F::ZERO; 128];
    let mut col_im = [F::ZERO; 128];

    for c in 0..n2 {
        for i1 in 0..n1 {
            let z = buf[i1 * n2 + c];
            col_re[i1] = z.re;
            col_im[i1] = z.im;
        }

        run_split_small_fft(n1, &mut col_re[..n1], &mut col_im[..n1], &v.tw1, inverse);

        scr_re[c].write(col_re[0]);
        scr_im[c].write(col_im[0]);

        for k1 in 1..n1 {
            let idx = k1 * n2 + c;
            let tw = Complex::new(v.tw_inter_soa[idx], v.tw_inter_soa[im_off + idx]);
            let z = kernels::portable::cmul_dir(Complex::new(col_re[k1], col_im[k1]), tw, inverse);
            scr_re[k1 * s_stride + c].write(z.re);
            scr_im[k1 * s_stride + c].write(z.im);
        }
    }

    for k1 in 0..n1 {
        let off = k1 * s_stride;
        // SAFETY: Pass A initialized `off .. off + n2` in both `scr_re` and `scr_im`.
        let (row_re, row_im) = unsafe {
            (
                assume_init_slice_mut(&mut scr_re[off..off + n2]),
                assume_init_slice_mut(&mut scr_im[off..off + n2]),
            )
        };

        run_split_small_fft(n2, row_re, row_im, &v.tw2, inverse);

        if let Some(sc) = scale {
            for k2 in 0..n2 {
                buf[k2 * n1 + k1] = Complex::new(row_re[k2] * sc, row_im[k2] * sc);
            }
        } else {
            for k2 in 0..n2 {
                buf[k2 * n1 + k1] = Complex::new(row_re[k2], row_im[k2]);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct VerticalSplitOpts<F: Float> {
    s_stride: usize,
    inverse: bool,
    scale: Option<F>,
}

fn run_vertical_four_step_portable_split<F: Float>(
    v: &VerticalFourStepData<F>,
    re: &mut [F],
    im: &mut [F],
    scr: kernels::split::SplitDstUninit<'_, F>,
    opts: VerticalSplitOpts<F>,
) {
    let (scr_re, scr_im) = (scr.re, scr.im);
    let VerticalSplitOpts {
        s_stride,
        inverse,
        scale,
    } = opts;
    let (n1, n2) = (v.n1, v.n2);
    let im_off = v.tw_inter_im_off;
    let mut col_re = [F::ZERO; 128];
    let mut col_im = [F::ZERO; 128];

    for c in 0..n2 {
        for i1 in 0..n1 {
            let idx = i1 * n2 + c;
            col_re[i1] = re[idx];
            col_im[i1] = im[idx];
        }

        run_split_small_fft(n1, &mut col_re[..n1], &mut col_im[..n1], &v.tw1, inverse);

        scr_re[c].write(col_re[0]);
        scr_im[c].write(col_im[0]);

        for k1 in 1..n1 {
            let idx = k1 * n2 + c;
            let tw = Complex::new(v.tw_inter_soa[idx], v.tw_inter_soa[im_off + idx]);
            let z = kernels::portable::cmul_dir(Complex::new(col_re[k1], col_im[k1]), tw, inverse);
            scr_re[k1 * s_stride + c].write(z.re);
            scr_im[k1 * s_stride + c].write(z.im);
        }
    }

    for k1 in 0..n1 {
        let off = k1 * s_stride;
        // SAFETY: Pass A initialized `off .. off + n2` in both `scr_re` and `scr_im`.
        let (row_re, row_im) = unsafe {
            (
                assume_init_slice_mut(&mut scr_re[off..off + n2]),
                assume_init_slice_mut(&mut scr_im[off..off + n2]),
            )
        };

        run_split_small_fft(n2, row_re, row_im, &v.tw2, inverse);

        if let Some(sc) = scale {
            for k2 in 0..n2 {
                let idx = k2 * n1 + k1;
                re[idx] = row_re[k2] * sc;
                im[idx] = row_im[k2] * sc;
            }
        } else {
            for k2 in 0..n2 {
                let idx = k2 * n1 + k1;
                re[idx] = row_re[k2];
                im[idx] = row_im[k2];
            }
        }
    }
}

/// Zen 5 2-sweep L1/L2 panel-fused Bailey 4-step FFT (AoS, in-place or out-of-place).
///
/// Cuts L2/L3 memory traffic from 10x–12x down to 4x (2 sweeps total) by fusing:
/// - Sweep 1: panel transpose `input -> L1d panel` + `plan1` + twiddle multiply + transpose `panel -> mid`.
/// - Sweep 2: `plan2` (with fused `scale`) on L1d row panels of `mid` + direct transpose `mid -> dst`.
pub(super) fn run_four_step_aos<F: Float>(
    fs: &FourStepData<F>,
    input: Option<&[Complex<F>]>,
    dst: &mut [Complex<F>],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let (n1, n2) = (fs.n1, fs.n2);
    let s1 = padded_trans_stride(n1);
    let s2 = padded_trans_stride(n2);
    let bw_max = four_step_aos_panel_width::<F>(n1, n2);
    let bh_max = four_step_aos_panel_width::<F>(n2, n1);
    let inverse = direction == Direction::Inverse;

    let (mid, rest) = stack.make_uninit::<Complex<F>>(n1 * s2);
    let (panel, rest) = rest.make_uninit::<Complex<F>>(bw_max * s1);
    let _sme2_region = kernels::sme2::try_enter_region();

    // Sweep 1: L1d-hot column panels (`input -> panel -> plan1 + twiddle -> mid`).
    let mut c0 = 0usize;
    while c0 < n2 {
        let bw = bw_max.min(n2 - c0);
        let src = input.unwrap_or(dst);
        transpose_complex_strided_uninit(&src[c0..], n2, &mut panel[..bw * s1], s1, n1, bw);

        let sme2_done = if s1 == n1 {
            // SAFETY: `s1 == n1` so transpose initialized every element in `panel[..bw * n1]`.
            let panel_init = unsafe { assume_init_slice_mut(&mut panel[..bw * n1]) };
            kernels::sme2::try_fft_batch_strided(panel_init, n1, n1, bw, inverse, None)
        } else {
            false
        };

        for dc in 0..bw {
            let i2 = c0 + dc;
            // SAFETY: transpose above initialized `panel[dc * s1 .. dc * s1 + n1]`.
            let row = unsafe { assume_init_slice_mut(&mut panel[dc * s1..dc * s1 + n1]) };

            if !sme2_done {
                fs.plan1.process_unchecked(row, direction, rest);
            }

            if i2 > 0 {
                let base = i2 * n1;
                kernels::cmul_slice_dir(&mut row[1..], &fs.twiddles[base + 1..base + n1], inverse);
            }
        }

        // SAFETY: `panel[dc * s1 + k1]` for `dc < bw, k1 < n1` is initialized.
        unsafe {
            transpose_complex_strided_uninit_to_uninit(
                &panel[..bw * s1],
                s1,
                &mut mid[c0..],
                s2,
                bw,
                n1,
            );
        }

        c0 += bw;
    }

    // Sweep 2: L1d-hot row panels (`mid -> plan2 (+ scale) -> direct transposed store into dst`).
    // For large out-of-place transforms whose working set exceeds `L3 / 2`, emit non-temporal
    // streaming stores (`_mm512_stream_pd`/`ps`) + trailing `_mm_sfence()` to eliminate DDR5 RFO traffic.
    let use_streaming = input.is_some() && should_use_streaming_stores::<F>(n1 * n2);
    let mut r0 = 0usize;
    while r0 < n1 {
        let bh = bh_max.min(n1 - r0);
        let sme2_done = if s2 == n2 {
            // SAFETY: `s2 == n2` so Sweep 1 initialized every element in `mid[r0*n2..(r0+bh)*n2]`.
            let mid_panel = unsafe { assume_init_slice_mut(&mut mid[r0 * n2..(r0 + bh) * n2]) };
            kernels::sme2::try_fft_batch_strided(mid_panel, n2, n2, bh, inverse, scale)
        } else {
            false
        };

        if !sme2_done {
            for dr in 0..bh {
                let k1 = r0 + dr;
                // SAFETY: Sweep 1 initialized `mid[k1 * s2 .. k1 * s2 + n2]` across all column panels.
                let row = unsafe { assume_init_slice_mut(&mut mid[k1 * s2..k1 * s2 + n2]) };
                fs.plan2
                    .process_scaled_unchecked(row, direction, scale, rest);
            }
        }

        // SAFETY: `mid[(r0 + dr) * s2 + k2]` for `dr < bh, k2 < n2` is initialized.
        unsafe {
            if use_streaming {
                transpose_complex_strided_from_uninit_streaming(
                    &mid[r0 * s2..],
                    s2,
                    &mut dst[r0..],
                    n1,
                    bh,
                    n2,
                );
            } else {
                transpose_complex_strided_from_uninit(
                    &mid[r0 * s2..],
                    s2,
                    &mut dst[r0..],
                    n1,
                    bh,
                    n2,
                );
            }
        }

        r0 += bh;
    }

    if use_streaming {
        streaming_store_fence();
    }
}

#[inline]
fn run_stage_split<F: Float>(
    stage: &StockhamStage<F>,
    src_re: &[F],
    src_im: &[F],
    dst_re: &mut [MaybeUninit<F>],
    dst_im: &mut [MaybeUninit<F>],
    inverse: bool,
) {
    let src = kernels::split::SplitSrc {
        re: src_re,
        im: src_im,
    };
    let dst = kernels::split::SplitDstUninit {
        re: dst_re,
        im: dst_im,
    };
    let params = kernels::split::SplitStageParams {
        m: stage.m,
        stride: stage.q,
        twiddles: &stage.twiddles,
        inverse,
    };

    match stage.radix {
        Radix::R2 => kernels::split::stage_radix2(src, dst, params),
        Radix::R3 => kernels::split::stage_radix3(src, dst, params),
        Radix::R4 => kernels::split::stage_radix4(src, dst, params),
        Radix::R5 => kernels::split::stage_radix5(src, dst, params),
        Radix::R7 => kernels::split::stage_radix7(src, dst, params),
        Radix::R8 => kernels::split::stage_radix8(src, dst, params),
        Radix::R16 => kernels::split::stage_radix16(src, dst, params),
    }
}

/// Native Split-Complex (SoA) Zen 5 2-sweep L1/L2 panel-fused Bailey 4-step FFT executing
/// directly on separate `(re, im)` planes with full-cache-line SIMD transposes and zero AoS packing.
pub(super) fn run_four_step_split_in_place<F: Float>(
    fs: &FourStepData<F>,
    re: &mut [F],
    im: &mut [F],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let (n1, n2) = (fs.n1, fs.n2);
    let s1 = padded_real_stride::<F>(n1);
    let s2 = padded_real_stride::<F>(n2);
    let bw_max = four_step_split_panel_width::<F>(n1, n2);
    let bh_max = four_step_split_panel_width::<F>(n2, n1);
    let mid_elems = n1 * s2;
    let mid_plane = split_plane_len(mid_elems);
    let pan_elems = bw_max * s1;
    let pan_plane = split_plane_len(pan_elems);
    let inverse = direction == Direction::Inverse;

    let (mid_re_pad, rest) = stack.make_uninit::<F>(mid_plane);
    let mid_re = &mut mid_re_pad[..mid_elems];
    let (mid_im, rest) = rest.make_uninit::<F>(mid_elems);
    let (pan_re_pad, rest) = rest.make_uninit::<F>(pan_plane);
    let pan_re = &mut pan_re_pad[..pan_elems];
    let (pan_im, rest) = rest.make_uninit::<F>(pan_elems);
    let _sme2_region = kernels::sme2::try_enter_region();

    // Sweep 1: L1d-hot column panels (`(re, im) -> panel -> plan1 + twiddle -> (mid_re, mid_im)`).
    let mut c0 = 0usize;
    while c0 < n2 {
        let bw = bw_max.min(n2 - c0);
        transpose_real_strided_uninit(&re[c0..], n2, &mut pan_re[..bw * s1], s1, n1, bw);
        transpose_real_strided_uninit(&im[c0..], n2, &mut pan_im[..bw * s1], s1, n1, bw);

        for dc in 0..bw {
            let i2 = c0 + dc;
            // SAFETY: transposes above initialized `pan_{re,im}[dc * s1 .. dc * s1 + n1]`.
            let row_re = unsafe { assume_init_slice_mut(&mut pan_re[dc * s1..dc * s1 + n1]) };
            let row_im = unsafe { assume_init_slice_mut(&mut pan_im[dc * s1..dc * s1 + n1]) };

            fs.plan1
                .process_split_scaled_unchecked(row_re, row_im, direction, None, rest);

            if i2 > 0 {
                let base = i2 * n1;
                kernels::split::cmul_split_by_complex_dir(
                    &mut row_re[1..],
                    &mut row_im[1..],
                    &fs.twiddles[base + 1..base + n1],
                    inverse,
                );
            }
        }

        // SAFETY: `pan_{re,im}[dc * s1 + k1]` for `dc < bw, k1 < n1` is initialized.
        unsafe {
            transpose_real_strided_uninit_to_uninit(
                &pan_re[..bw * s1],
                s1,
                &mut mid_re[c0..],
                s2,
                bw,
                n1,
            );
            transpose_real_strided_uninit_to_uninit(
                &pan_im[..bw * s1],
                s1,
                &mut mid_im[c0..],
                s2,
                bw,
                n1,
            );
        }

        c0 += bw;
    }

    // Sweep 2: L1d-hot row panels (`(mid_re, mid_im) -> plan2 (+ scale) -> direct transposed store`).
    let mut r0 = 0usize;
    while r0 < n1 {
        let bh = bh_max.min(n1 - r0);

        for dr in 0..bh {
            let k1 = r0 + dr;
            let range = k1 * s2..k1 * s2 + n2;
            // SAFETY: Sweep 1 initialized `mid_{re,im}[k1 * s2 .. k1 * s2 + n2]`.
            let row_re = unsafe { assume_init_slice_mut(&mut mid_re[range.clone()]) };
            let row_im = unsafe { assume_init_slice_mut(&mut mid_im[range]) };

            fs.plan2
                .process_split_scaled_unchecked(row_re, row_im, direction, scale, rest);
        }

        // SAFETY: `mid_{re,im}[(r0 + dr) * s2 + k2]` for `dr < bh, k2 < n2` is initialized.
        unsafe {
            transpose_real_strided_from_uninit(&mid_re[r0 * s2..], s2, &mut re[r0..], n1, bh, n2);
            transpose_real_strided_from_uninit(&mid_im[r0 * s2..], s2, &mut im[r0..], n1, bh, n2);
        }

        r0 += bh;
    }
}

pub(super) fn run_stockham_split_in_place<F: Float>(
    stages: &[StockhamStage<F>],
    re: &mut [F],
    im: &mut [F],
    scr_re_uninit: &mut [MaybeUninit<F>],
    scr_im_uninit: &mut [MaybeUninit<F>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty());

    run_stage_split(&stages[0], re, im, scr_re_uninit, scr_im_uninit, inverse);

    // SAFETY: `run_stage_split` initializes all `n` elements of both scratch slices.
    let scr_re = unsafe { assume_init_slice_mut(scr_re_uninit) };
    let scr_im = unsafe { assume_init_slice_mut(scr_im_uninit) };

    let mut in_buffer = false;
    for stage in &stages[1..] {
        if in_buffer {
            // SAFETY: `run_stage_split` only writes initialized values into both destinations.
            let (dr, di) = unsafe { (as_uninit_slice_mut(scr_re), as_uninit_slice_mut(scr_im)) };
            run_stage_split(stage, re, im, dr, di, inverse);
        } else {
            // SAFETY: `run_stage_split` only writes initialized values into both destinations.
            let (dr, di) = unsafe { (as_uninit_slice_mut(re), as_uninit_slice_mut(im)) };
            run_stage_split(stage, scr_re, scr_im, dr, di, inverse);
        }

        in_buffer = !in_buffer;
    }

    if !in_buffer {
        re.copy_from_slice(scr_re);
        im.copy_from_slice(scr_im);
    }
}

pub(super) fn run_dif_split_split_in_place<F: Float>(
    d: &DifSplitData<F>,
    re: &mut [F],
    im: &mut [F],
    direction: Direction,
    scale: Option<F>,
    stack: &mut MemStack,
) {
    let m = d.m;
    let stride = dif_padded_stride_real::<F>(m);
    let elems = d.radix * stride;
    let plane = split_plane_len(elems);
    let inverse = direction == Direction::Inverse;

    let (scr_re_padded, rest) = stack.make_uninit::<F>(plane);
    let scr_re_uninit = &mut scr_re_padded[..elems];
    let (scr_im_uninit, rest) = rest.make_uninit::<F>(elems);

    let src = kernels::split::SplitSrc { re, im };
    let dst = kernels::split::SplitDstUninit {
        re: scr_re_uninit,
        im: scr_im_uninit,
    };
    let params = kernels::split::SplitStageParams {
        m,
        stride,
        twiddles: &d.twiddles,
        inverse,
    };

    match d.radix {
        4 => kernels::split::dif_split_radix4(src, dst, params),
        8 => kernels::split::dif_split_radix8(src, dst, params),
        _ => unreachable!(),
    }

    for p in 0..d.radix {
        let range = p * stride..p * stride + m;
        // SAFETY: Step 1 initialized `p * stride .. p * stride + m` in both scratch planes.
        let (row_re, row_im) = unsafe {
            (
                assume_init_slice_mut(&mut scr_re_uninit[range.clone()]),
                assume_init_slice_mut(&mut scr_im_uninit[range]),
            )
        };
        d.sub
            .process_split_scaled_unchecked(row_re, row_im, direction, scale, rest);
    }

    // SAFETY: all `p in 0..d.radix, q in 0..m` slots in `scr_re_uninit` and `scr_im_uninit` are initialized.
    unsafe {
        kernels::split::dif_interleave_split(
            scr_re_uninit,
            scr_im_uninit,
            re,
            im,
            d.radix,
            m,
            stride,
        );
    }
}

pub(super) fn run_stockham_in_place<F: Float>(
    stages: &[StockhamStage<F>],
    buffer: &mut [Complex<F>],
    scratch_uninit: &mut [MaybeUninit<Complex<F>>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty());

    run_stage(&stages[0], buffer, scratch_uninit, inverse);

    // SAFETY: `run_stage` initializes all `n` elements of `scratch_uninit`.
    let scratch = unsafe { assume_init_slice_mut(scratch_uninit) };

    let mut in_buffer = false;
    for stage in &stages[1..] {
        if in_buffer {
            // SAFETY: `run_stage` only writes initialized values into `dst`.
            let dst = unsafe { as_uninit_slice_mut(scratch) };
            run_stage(stage, buffer, dst, inverse);
        } else {
            // SAFETY: `run_stage` only writes initialized values into `dst`.
            let dst = unsafe { as_uninit_slice_mut(buffer) };
            run_stage(stage, scratch, dst, inverse);
        }
        in_buffer = !in_buffer;
    }

    if !in_buffer {
        buffer.copy_from_slice(scratch);
    }
}

/// Run an odd-length sequence of Stockham stages starting in `scratch` and landing directly
/// in `output` with zero extra copy passes.
pub(super) fn run_stockham_from_scratch_to_output<F: Float>(
    stages: &[StockhamStage<F>],
    scratch: &mut [Complex<F>],
    output: &mut [Complex<F>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty() && !stages.len().is_multiple_of(2));

    // SAFETY: `run_stage` writes initialized values into every slot of `output`.
    run_stage(
        &stages[0],
        scratch,
        unsafe { as_uninit_slice_mut(output) },
        inverse,
    );

    let mut in_output = true;
    for stage in &stages[1..] {
        if in_output {
            // SAFETY: `run_stage` only writes initialized values into `scratch`.
            let dst = unsafe { as_uninit_slice_mut(scratch) };
            run_stage(stage, output, dst, inverse);
        } else {
            // SAFETY: `run_stage` only writes initialized values into `output`.
            let dst = unsafe { as_uninit_slice_mut(output) };
            run_stage(stage, scratch, dst, inverse);
        }

        in_output = !in_output;
    }

    debug_assert!(in_output);
}

pub(super) fn run_stockham_out_of_place<F: Float>(
    stages: &[StockhamStage<F>],
    input: &[Complex<F>],
    output: &mut [Complex<F>],
    scratch_uninit: &mut [MaybeUninit<Complex<F>>],
    inverse: bool,
) {
    debug_assert!(!stages.is_empty());

    if stages.len().is_multiple_of(2) {
        // Even number of stages: input -> scratch -> output -> ... -> output (zero copies).
        run_stage(&stages[0], input, scratch_uninit, inverse);

        // SAFETY: `run_stage` initialized all elements of `scratch_uninit`.
        let scratch = unsafe { assume_init_slice_mut(scratch_uninit) };

        let mut in_output = false;
        for stage in &stages[1..] {
            if in_output {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(scratch) };
                run_stage(stage, output, dst, inverse);
            } else {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(output) };
                run_stage(stage, scratch, dst, inverse);
            }
            in_output = !in_output;
        }

        debug_assert!(in_output);
    } else {
        // Odd number of stages: input -> output -> scratch -> ... -> output (zero copies).
        // SAFETY: `run_stage` only writes initialized values into `output`.
        run_stage(
            &stages[0],
            input,
            unsafe { as_uninit_slice_mut(output) },
            inverse,
        );

        if stages.len() == 1 {
            return;
        }

        run_stage(&stages[1], output, scratch_uninit, inverse);

        // SAFETY: `run_stage` initialized all elements of `scratch_uninit`.
        let scratch = unsafe { assume_init_slice_mut(scratch_uninit) };

        let mut in_output = false;
        for stage in &stages[2..] {
            if in_output {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(scratch) };
                run_stage(stage, output, dst, inverse);
            } else {
                // SAFETY: `run_stage` only writes initialized values.
                let dst = unsafe { as_uninit_slice_mut(output) };
                run_stage(stage, scratch, dst, inverse);
            }
            in_output = !in_output;
        }

        debug_assert!(in_output);
    }
}
