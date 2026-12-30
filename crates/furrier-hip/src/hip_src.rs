//! Externalized HIP C++ compute kernel sources for `furrier-hip` (`FP32`, ~48-bit `ds_float2`,
//! native `FP64` for CDNA GPUs, and `FP16` storage with `FP32` compute accumulation).
//!
//! Shader sources live in `crates/furrier-hip/shaders/*.hip` and are embedded via `include_str!`
//! alongside runtime-generated `TW512_TBL[256]` constant lookup tables. Compiled lazily at runtime
//! via `cauldrun-hip` (`hiprtc`) targeting the detected `gfxXXXX` architecture and cached in-memory
//! and on-disk via SHA-256 HSACO keys. Zero build-time `hipcc` or ROCm C++ SDK headers are required.
#![forbid(unsafe_code)]

use std::fmt::Write;

use broomstick_core::Float;
use cauldrun_hip::{DS_FLOAT2_HIP_HEADER, f64_to_ds};

const COMMON_PARAMS_HIP: &str = include_str!("../shaders/common_params.hip");
const PREAMBLE_F32: &str = include_str!("../shaders/preamble_f32.hip");
const PREAMBLE_DS: &str = include_str!("../shaders/preamble_ds.hip");
const PREAMBLE_F64: &str = include_str!("../shaders/preamble_f64.hip");
const KERNELS_F16_HIP: &str = include_str!("../shaders/fp16.hip");
const KERNELS_TCFFT_HIP: &str = include_str!("../shaders/tcfft_wmma.hip");

const KERNELS_BODY_SHARDS: &[&str] = &[
    include_str!("../shaders/butterflies.hip"),
    include_str!("../shaders/wave32_cores.hip"),
    include_str!("../shaders/fft1d_wave32.hip"),
    include_str!("../shaders/rfft_wave32.hip"),
    include_str!("../shaders/four_step.hip"),
    include_str!("../shaders/fft2d_lds.hip"),
    include_str!("../shaders/stockham.hip"),
    include_str!("../shaders/transpose_bluestein_rfft.hip"),
    include_str!("../shaders/spectral_and_torus.hip"),
    include_str!("../shaders/conv_ols.hip"),
    include_str!("../shaders/nufft.hip"),
    include_str!("../shaders/apft_and_dct.hip"),
];

fn gen_tw512_table_f32() -> String {
    let mut s = String::from("__device__ __constant__ float2 TW512_TBL[256] = {\n");

    for k in 0..256usize {
        let angle_pi = (2.0 * (k as f64)) / 512.0;
        let (sin_v, cos_v) = angle_pi.sin_cos_pi();
        let _ = writeln!(
            s,
            "    {{{:.9e}f, {:.9e}f}},",
            cos_v as f32,
            (-sin_v) as f32
        );
    }

    s.push_str("};\n");
    s
}

fn gen_tw512_table_ds() -> String {
    let mut s = String::from("__device__ __constant__ float4 TW512_TBL[256] = {\n");

    for k in 0..256usize {
        let angle_pi = (2.0 * (k as f64)) / 512.0;
        let (sin_v, cos_v) = angle_pi.sin_cos_pi();
        let [cr_hi, cr_lo] = f64_to_ds(cos_v);
        let [ci_hi, ci_lo] = f64_to_ds(-sin_v);
        let _ = writeln!(
            s,
            "    {{{cr_hi:.9e}f, {cr_lo:.9e}f, {ci_hi:.9e}f, {ci_lo:.9e}f}},"
        );
    }

    s.push_str("};\n");
    s
}

fn gen_tw512_table_f64() -> String {
    let mut s = String::from("__device__ __constant__ double2 TW512_TBL[256] = {\n");

    for k in 0..256usize {
        let angle_pi = (2.0 * (k as f64)) / 512.0;
        let (sin_v, cos_v) = angle_pi.sin_cos_pi();
        let _ = writeln!(s, "    {{{cos_v:.17e}, {:.17e}}},", -sin_v);
    }

    s.push_str("};\n");
    s
}

fn assemble_source(
    header: Option<&str>,
    tw: &str,
    preamble: Option<&str>,
    body_shards: &[&str],
) -> String {
    let cap = header.map_or(0, |h| h.len() + 1)
        + 1
        + COMMON_PARAMS_HIP.len()
        + 1
        + tw.len()
        + 1
        + preamble.map_or(0, |p| 1 + p.len() + 1)
        + 1
        + body_shards.iter().map(|s| s.len() + 1).sum::<usize>();

    let mut out = String::with_capacity(cap);

    if let Some(h) = header {
        out.push_str(h);
        out.push('\n');
    }

    out.push('\n');
    out.push_str(COMMON_PARAMS_HIP);
    out.push('\n');
    out.push_str(tw);
    out.push('\n');

    if let Some(p) = preamble {
        out.push('\n');
        out.push_str(p);
        out.push('\n');
    }

    out.push('\n');

    for (idx, shard) in body_shards.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }

        out.push_str(shard);
    }

    out
}

/// Full HIP C++ source module for native `FP32` FFT and DSP kernels.
pub(crate) fn source_f32() -> String {
    let tw = gen_tw512_table_f32();
    assemble_source(None, &tw, Some(PREAMBLE_F32), KERNELS_BODY_SHARDS)
}

/// Full HIP C++ source module for ~48-bit `ds_float2` (`-ffp-contract=off`) FFT and DSP kernels.
pub(crate) fn source_ds() -> String {
    let tw = gen_tw512_table_ds();
    assemble_source(
        Some(DS_FLOAT2_HIP_HEADER),
        &tw,
        Some(PREAMBLE_DS),
        KERNELS_BODY_SHARDS,
    )
}

/// Full HIP C++ source module for native IEEE-754 `FP64` (CDNA) FFT and DSP kernels.
pub(crate) fn source_f64() -> String {
    let tw = gen_tw512_table_f64();
    assemble_source(None, &tw, Some(PREAMBLE_F64), KERNELS_BODY_SHARDS)
}

/// Full HIP C++ source module for `FP16` (`_Float16` packed `half2`) FFT kernels with `FP32` compute.
pub(crate) fn source_f16() -> String {
    let tw = gen_tw512_table_f32();
    assemble_source(None, &tw, None, &[KERNELS_F16_HIP])
}

/// Full HIP C++ source module for RDNA 4 (`gfx1201`) `16x16x16` `FP16`/`BF16` WMMA radix-16 `tcFFT`.
pub(crate) fn source_tcfft() -> String {
    let tw = gen_tw512_table_f32();
    assemble_source(None, &tw, None, &[KERNELS_TCFFT_HIP])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembled_sources_contain_expected_headers_and_balanced_conditionals() {
        for (label, src, marker) in [
            ("f32", source_f32(), "#define FURRIER_IS_F32 1"),
            ("ds", source_ds(), "#define FURRIER_IS_DS 1"),
            ("f64", source_f64(), "#define FURRIER_IS_F64 1"),
            ("f16", source_f16(), "struct Half2Bits"),
        ] {
            assert!(
                src.contains("struct LdsMixedParams"),
                "{label} missing params"
            );
            assert!(
                src.contains("struct ChannelizerParams"),
                "{label} missing ChannelizerParams"
            );
            assert!(
                src.contains("struct NufftBatched1dParams"),
                "{label} missing NufftBatched1dParams"
            );
            assert!(src.contains("TW512_TBL[256]"), "{label} missing TW512_TBL");
            assert!(src.contains(marker), "{label} missing marker {marker}");

            if label != "f16" {
                for kernel in [
                    "czt_prep_real",
                    "channelizer_analyze_fir_complex",
                    "channelizer_analyze_fir_real",
                    "channelizer_synthesize_fir_complex",
                    "nufft_double2_to_ds_batched",
                    "nufft_spread_1d_batched",
                    "nufft_deconvolve_1d_batched",
                    "nufft_pad_deconvolve_1d_batched",
                    "nufft_interp_1d_batched",
                    "conv2d_ols_gather",
                    "conv2d_ols_scatter",
                    "conv3d_ols_gather",
                    "conv3d_ols_scatter",
                ] {
                    assert!(src.contains(kernel), "{label} missing kernel `{kernel}`");
                }
            } else {
                for kernel in [
                    "transpose_2d_f16",
                    "rfft_f16_unpack_even",
                    "irfft_f16_pack_even",
                    "rfft_f16_real_to_complex",
                    "rfft_f16_slice_spectrum",
                    "rfft_f16_expand_hermitian",
                    "rfft_f16_complex_to_real",
                ] {
                    assert!(
                        src.contains(kernel),
                        "{label} missing FP16 kernel `{kernel}`"
                    );
                }
            }

            let mut depth = 0isize;

            for line in src.lines() {
                let trimmed = line.trim();

                if trimmed.starts_with("#if") {
                    depth += 1;
                } else if trimmed.starts_with("#endif") {
                    depth -= 1;
                }

                assert!(depth >= 0, "{label} unmatched #endif");
            }

            assert_eq!(depth, 0, "{label} unbalanced preprocessor #if/#endif");
        }
    }
}
