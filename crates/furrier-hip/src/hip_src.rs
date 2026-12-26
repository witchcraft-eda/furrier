//! Embedded HIP C++ compute kernel sources for `furrier-hip` (`FP32`, ~48-bit `ds_float2`,
//! native `FP64` for CDNA GPUs, and `FP16` storage with `FP32` compute accumulation).
//!
//! Includes RDNA 4 (`gfx1201`) `wave32` `__shfl_xor`/`__shfl` intra-wavefront butterflies,
//! 32-bank conflict-free SoA `64 KiB` LDS padding (`pad32(i) = i + (i >> 5) + (i >> 10)`),
//! single-pass LDS FFTs up to `N = 8192` (`FP16`) / `4096` (`FP32`) / `2048` (`ds_float2`),
//! fused 2-pass 4-step FFTs up to `N = 65536`, fused single-pass RFFT/IRFFT, 32x32 SoA
//! transposes, GPU torus scatter/gather, GPU NUFFT spreading/interpolation, and GPU overlap-add.
//!
//! Compiled lazily at runtime via `cauldrun-hip` (`hiprtc`) targeting the detected `gfxXXXX`
//! architecture and cached in-memory and on-disk via SHA-256 HSACO keys. Zero build-time
//! `hipcc` or ROCm C++ SDK headers are required.
#![forbid(unsafe_code)]

use std::fmt::Write;

use broomstick_core::Float;
use cauldrun_hip::{DS_FLOAT2_HIP_HEADER, f64_to_ds};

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

const COMMON_PARAMS_HIP: &str = r#"
struct LdsMixedParams {
    unsigned int n;
    unsigned int num_stages;
    unsigned int inverse;
    unsigned int batch;
    float scale_hi;
    float scale_lo;
    double scale_f64;
    unsigned int radices[10];
    unsigned int ms[10];
    unsigned int qs[10];
    unsigned int tw_offsets[10];
};

struct Wave32FftParams {
    unsigned int n;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct FourStepPassParams {
    unsigned int n1;
    unsigned int n2;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
    unsigned int need_scale;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct StockhamParams {
    unsigned int n;
    unsigned int m;
    unsigned int q;
    unsigned int batch;
    unsigned int tw_offset;
    unsigned int inverse;
    unsigned int _pad0;
    unsigned int _pad1;
};

struct FourStepTwiddleParams {
    unsigned int total;
    unsigned int mat_len;
    unsigned int inverse;
    unsigned int _pad0;
};

struct ScaleCopyParams {
    unsigned int count;
    unsigned int _pad0;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct BluesteinParams {
    unsigned int n;
    unsigned int m;
    unsigned int batch;
    unsigned int inverse;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct RfftParams {
    unsigned int n;
    unsigned int half_n;
    unsigned int spec_len;
    unsigned int batch;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct RfftWave32Params {
    unsigned int half_n;
    unsigned int spec_len;
    unsigned int batch;
    unsigned int p_cap;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct TransposeParams {
    unsigned int rows;
    unsigned int cols;
    unsigned int batch;
    unsigned int _pad;
};

struct PointwiseMulParams {
    unsigned int spec_len;
    unsigned int batch;
};

struct ConvolveBlocksParams {
    unsigned int sig_len;
    unsigned int full_len;
    unsigned int block_len;
    unsigned int fft_len;
    unsigned int num_blocks;
    unsigned int _pad;
};

struct IstftOverlapParams {
    unsigned int target_len;
    unsigned int win_len;
    unsigned int hop_len;
    unsigned int nfft;
    unsigned int num_frames;
    unsigned int pad_left;
};

struct PsdAccumParams {
    unsigned int spec_len;
    unsigned int num_segments;
    unsigned int one_sided;
    unsigned int nfft;
    double scale_f64;
};

struct WindowFrameParams {
    unsigned int sig_len;
    unsigned int seg_len;
    unsigned int hop_len;
    unsigned int nfft;
    unsigned int num_frames;
    unsigned int pad_left;
    unsigned int detrend_mode; // 0 = none, 1 = constant, 2 = linear
    unsigned int _pad;
};

struct TorusToneMapEntry {
    unsigned int pos_idx;
    unsigned int conj_idx;
    unsigned int kind; // 0 = DC, 1 = Direct, 2 = Conjugated, 3 = DcCol
    unsigned int _pad;
};

struct TorusMapParams {
    unsigned int num_tones;
    unsigned int spec_buf_len;
    unsigned int batch;
    unsigned int _pad;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct NufftDeconvParams {
    unsigned int n_modes;
    unsigned int n_grid;
    unsigned int sign_pos;
    unsigned int _pad;
};

struct NufftDeconv2dParams {
    unsigned int m1;
    unsigned int m2;
    unsigned int g1;
    unsigned int g2;
    unsigned int sign_pos;
    unsigned int _pad;
};

struct NufftInterp1dParams {
    unsigned int n_pts;
    unsigned int n_grid;
    unsigned int width;
    unsigned int _pad;
    double beta;
};

struct NufftInterp2dParams {
    unsigned int n_pts;
    unsigned int g1;
    unsigned int g2;
    unsigned int width;
    double beta;
};

struct NufftDeconv3dParams {
    unsigned int m1;
    unsigned int m2;
    unsigned int m3;
    unsigned int g1;
    unsigned int g2;
    unsigned int g3;
    unsigned int sign_pos;
    unsigned int _pad;
};

struct NufftInterp3dParams {
    unsigned int n_pts;
    unsigned int g1;
    unsigned int g2;
    unsigned int g3;
    unsigned int width;
    unsigned int _pad;
    double beta;
};

struct ApftBatchParams {
    unsigned int num_samples;
    unsigned int num_tones;
    unsigned int num_dof;
    unsigned int batch;
};

struct ZeroU32Params {
    unsigned int count_u32;
    unsigned int _pad;
};

struct ThreeStepP1Params {
    unsigned int n1;
    unsigned int n2;
    unsigned int n3;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
};

struct ThreeStepP2Params {
    unsigned int n1;
    unsigned int n2;
    unsigned int n3;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
};

struct Fft2dLdsParams {
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
    unsigned int need_scale;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct DctParams {
    unsigned int n;
    unsigned int spec_len;
    unsigned int batch;
    unsigned int flags;
    float scale0_hi;
    float scale0_lo;
    float scale_hi;
    float scale_lo;
    double scale0_f64;
    double scale_f64;
};

// 32-bank conflict-free LDS indexing for RDNA 4 (32 banks x 4B):
// Strictly injective and 0-conflict for every power-of-2 stride 1..1024.
__device__ __forceinline__ unsigned int pad32(unsigned int i) {
    return i + (i >> 5) + (i >> 10);
}
"#;

const PREAMBLE_F32: &str = r#"
#define FURRIER_IS_F32 1
typedef float2 Cplx;
typedef float RealT;

__device__ __forceinline__ Cplx c_zero() { return make_float2(0.0f, 0.0f); }
__device__ __forceinline__ Cplx c_make(RealT r, RealT i) { return make_float2(r, i); }
__device__ __forceinline__ RealT r_zero() { return 0.0f; }
__device__ __forceinline__ RealT r_from_f64(double v) { return (float)v; }
__device__ __forceinline__ RealT r_from_params(float hi, float /*lo*/, double /*d*/) { return hi; }
__device__ __forceinline__ RealT r_from_ds_const(float hi, float /*lo*/, double /*d*/) { return hi; }
__device__ __forceinline__ RealT r_neg(RealT a) { return -a; }
__device__ __forceinline__ RealT r_add(RealT a, RealT b) { return a + b; }
__device__ __forceinline__ RealT r_sub(RealT a, RealT b) { return a - b; }
__device__ __forceinline__ RealT r_mul(RealT a, RealT b) { return a * b; }
__device__ __forceinline__ RealT c_re(Cplx a) { return a.x; }
__device__ __forceinline__ RealT c_im(Cplx a) { return a.y; }
__device__ __forceinline__ Cplx c_neg(Cplx a) { return make_float2(-a.x, -a.y); }
__device__ __forceinline__ Cplx c_add(Cplx a, Cplx b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ Cplx c_sub(Cplx a, Cplx b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ Cplx c_conj(Cplx a) { return make_float2(a.x, -a.y); }
__device__ __forceinline__ Cplx c_mul(Cplx a, Cplx b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ Cplx c_scale(Cplx a, RealT s) { return make_float2(a.x * s, a.y * s); }
__device__ __forceinline__ Cplx c_mul_i(Cplx a) { return make_float2(-a.y, a.x); }
__device__ __forceinline__ Cplx c_mul_neg_i(Cplx a) { return make_float2(a.y, -a.x); }
__device__ __forceinline__ double c_norm2_f64(Cplx a) {
    double rx = (double)a.x;
    double ry = (double)a.y;
    return rx * rx + ry * ry;
}
__device__ __forceinline__ double r_to_f64(RealT a) { return (double)a; }

__device__ __forceinline__ Cplx c_shfl_xor(Cplx v, int mask) {
    return make_float2(__shfl_xor(v.x, mask, 32), __shfl_xor(v.y, mask, 32));
}
__device__ __forceinline__ Cplx c_shfl(Cplx v, int lane) {
    return make_float2(__shfl(v.x, lane, 32), __shfl(v.y, lane, 32));
}
__device__ __forceinline__ Cplx lds_load(const unsigned char* smem, unsigned int p_cap, unsigned int i) {
    const float* re = reinterpret_cast<const float*>(smem);
    const float* im = re + p_cap;
    unsigned int pi = pad32(i);
    return make_float2(re[pi], im[pi]);
}
__device__ __forceinline__ void lds_store(unsigned char* smem, unsigned int p_cap, unsigned int i, Cplx v) {
    float* re = reinterpret_cast<float*>(smem);
    float* im = re + p_cap;
    unsigned int pi = pad32(i);
    re[pi] = v.x;
    im[pi] = v.y;
}
"#;

const PREAMBLE_DS: &str = r#"
#define FURRIER_IS_DS 1
typedef float4 Cplx;
typedef float2 RealT;

__device__ __forceinline__ Cplx c_zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
__device__ __forceinline__ Cplx c_make(RealT r, RealT i) { return make_float4(r.x, r.y, i.x, i.y); }
__device__ __forceinline__ RealT r_zero() { return ds_make(0.0f, 0.0f); }
__device__ __forceinline__ RealT r_from_f64(double v) {
    float hi = (float)v;
    float lo = (float)(v - (double)hi);
    return ds_make(hi, lo);
}
__device__ __forceinline__ RealT r_from_params(float hi, float lo, double /*d*/) { return ds_make(hi, lo); }
__device__ __forceinline__ RealT r_from_ds_const(float hi, float lo, double /*d*/) { return ds_make(hi, lo); }
__device__ __forceinline__ RealT r_neg(RealT a) { return ds_neg(a); }
__device__ __forceinline__ RealT r_add(RealT a, RealT b) { return ds_add(a, b); }
__device__ __forceinline__ RealT r_sub(RealT a, RealT b) { return ds_sub(a, b); }
__device__ __forceinline__ RealT r_mul(RealT a, RealT b) { return ds_mul(a, b); }
__device__ __forceinline__ RealT c_re(Cplx a) { return ds_make(a.x, a.y); }
__device__ __forceinline__ RealT c_im(Cplx a) { return ds_make(a.z, a.w); }
__device__ __forceinline__ Cplx c_neg(Cplx a) { return make_float4(-a.x, -a.y, -a.z, -a.w); }
__device__ __forceinline__ Cplx c_add(Cplx a, Cplx b) {
    float2 re = ds_add(ds_make(a.x, a.y), ds_make(b.x, b.y));
    float2 im = ds_add(ds_make(a.z, a.w), ds_make(b.z, b.w));
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_sub(Cplx a, Cplx b) {
    float2 re = ds_sub(ds_make(a.x, a.y), ds_make(b.x, b.y));
    float2 im = ds_sub(ds_make(a.z, a.w), ds_make(b.z, b.w));
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_conj(Cplx a) { return make_float4(a.x, a.y, -a.z, -a.w); }
__device__ __forceinline__ Cplx c_mul(Cplx a, Cplx b) {
    float2 ar = ds_make(a.x, a.y);
    float2 ai = ds_make(a.z, a.w);
    float2 br = ds_make(b.x, b.y);
    float2 bi = ds_make(b.z, b.w);
    float2 re = ds_sub(ds_mul(ar, br), ds_mul(ai, bi));
    float2 im = ds_add(ds_mul(ar, bi), ds_mul(ai, br));
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_scale(Cplx a, RealT s) {
    float2 re = ds_mul(ds_make(a.x, a.y), s);
    float2 im = ds_mul(ds_make(a.z, a.w), s);
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_mul_i(Cplx a) { return make_float4(-a.z, -a.w, a.x, a.y); }
__device__ __forceinline__ Cplx c_mul_neg_i(Cplx a) { return make_float4(a.z, a.w, -a.x, -a.y); }
__device__ __forceinline__ double c_norm2_f64(Cplx a) {
    double rx = (double)a.x + (double)a.y;
    double ry = (double)a.z + (double)a.w;
    return rx * rx + ry * ry;
}
__device__ __forceinline__ double r_to_f64(RealT a) { return (double)a.x + (double)a.y; }

__device__ __forceinline__ Cplx c_shfl_xor(Cplx v, int mask) {
    return make_float4(
        __shfl_xor(v.x, mask, 32), __shfl_xor(v.y, mask, 32),
        __shfl_xor(v.z, mask, 32), __shfl_xor(v.w, mask, 32));
}
__device__ __forceinline__ Cplx c_shfl(Cplx v, int lane) {
    return make_float4(
        __shfl(v.x, lane, 32), __shfl(v.y, lane, 32),
        __shfl(v.z, lane, 32), __shfl(v.w, lane, 32));
}
__device__ __forceinline__ Cplx lds_load(const unsigned char* smem, unsigned int p_cap, unsigned int i) {
    const float* r0 = reinterpret_cast<const float*>(smem);
    const float* r1 = r0 + p_cap;
    const float* i0 = r1 + p_cap;
    const float* i1 = i0 + p_cap;
    unsigned int pi = pad32(i);
    return make_float4(r0[pi], r1[pi], i0[pi], i1[pi]);
}
__device__ __forceinline__ void lds_store(unsigned char* smem, unsigned int p_cap, unsigned int i, Cplx v) {
    float* r0 = reinterpret_cast<float*>(smem);
    float* r1 = r0 + p_cap;
    float* i0 = r1 + p_cap;
    float* i1 = i0 + p_cap;
    unsigned int pi = pad32(i);
    r0[pi] = v.x; r1[pi] = v.y; i0[pi] = v.z; i1[pi] = v.w;
}
"#;

const PREAMBLE_F64: &str = r#"
#define FURRIER_IS_F64 1
typedef double2 Cplx;
typedef double RealT;

__device__ __forceinline__ Cplx c_zero() { return make_double2(0.0, 0.0); }
__device__ __forceinline__ Cplx c_make(RealT r, RealT i) { return make_double2(r, i); }
__device__ __forceinline__ RealT r_zero() { return 0.0; }
__device__ __forceinline__ RealT r_from_f64(double v) { return v; }
__device__ __forceinline__ RealT r_from_params(float /*hi*/, float /*lo*/, double d) { return d; }
__device__ __forceinline__ RealT r_from_ds_const(float /*hi*/, float /*lo*/, double d) { return d; }
__device__ __forceinline__ RealT r_neg(RealT a) { return -a; }
__device__ __forceinline__ RealT r_add(RealT a, RealT b) { return a + b; }
__device__ __forceinline__ RealT r_sub(RealT a, RealT b) { return a - b; }
__device__ __forceinline__ RealT r_mul(RealT a, RealT b) { return a * b; }
__device__ __forceinline__ RealT c_re(Cplx a) { return a.x; }
__device__ __forceinline__ RealT c_im(Cplx a) { return a.y; }
__device__ __forceinline__ Cplx c_neg(Cplx a) { return make_double2(-a.x, -a.y); }
__device__ __forceinline__ Cplx c_add(Cplx a, Cplx b) { return make_double2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ Cplx c_sub(Cplx a, Cplx b) { return make_double2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ Cplx c_conj(Cplx a) { return make_double2(a.x, -a.y); }
__device__ __forceinline__ Cplx c_mul(Cplx a, Cplx b) {
    return make_double2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ Cplx c_scale(Cplx a, RealT s) { return make_double2(a.x * s, a.y * s); }
__device__ __forceinline__ Cplx c_mul_i(Cplx a) { return make_double2(-a.y, a.x); }
__device__ __forceinline__ Cplx c_mul_neg_i(Cplx a) { return make_double2(a.y, -a.x); }
__device__ __forceinline__ double c_norm2_f64(Cplx a) { return a.x * a.x + a.y * a.y; }
__device__ __forceinline__ double r_to_f64(RealT a) { return a; }

__device__ __forceinline__ double d_shfl_xor(double v, int mask) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(v);
    int lo = __shfl_xor((int)(bits & 0xFFFFFFFFULL), mask, 32);
    int hi = __shfl_xor((int)(bits >> 32), mask, 32);
    unsigned long long out = ((unsigned long long)(unsigned int)lo) | (((unsigned long long)(unsigned int)hi) << 32);
    return __longlong_as_double((long long)out);
}
__device__ __forceinline__ double d_shfl(double v, int lane) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(v);
    int lo = __shfl((int)(bits & 0xFFFFFFFFULL), lane, 32);
    int hi = __shfl((int)(bits >> 32), lane, 32);
    unsigned long long out = ((unsigned long long)(unsigned int)lo) | (((unsigned long long)(unsigned int)hi) << 32);
    return __longlong_as_double((long long)out);
}
__device__ __forceinline__ Cplx c_shfl_xor(Cplx v, int mask) {
    return make_double2(d_shfl_xor(v.x, mask), d_shfl_xor(v.y, mask));
}
__device__ __forceinline__ Cplx c_shfl(Cplx v, int lane) {
    return make_double2(d_shfl(v.x, lane), d_shfl(v.y, lane));
}
__device__ __forceinline__ Cplx lds_load(const unsigned char* smem, unsigned int p_cap, unsigned int i) {
    const double* re = reinterpret_cast<const double*>(smem);
    const double* im = re + p_cap;
    unsigned int pi = pad32(i);
    return make_double2(re[pi], im[pi]);
}
__device__ __forceinline__ void lds_store(unsigned char* smem, unsigned int p_cap, unsigned int i, Cplx v) {
    double* re = reinterpret_cast<double*>(smem);
    double* im = re + p_cap;
    unsigned int pi = pad32(i);
    re[pi] = v.x;
    im[pi] = v.y;
}
"#;

const KERNELS_BODY_HIP: &str = r#"
// ---- Constant W_512 lookup (covers W_16, W_32, W_64, W_128, W_256, W_512 in registers) ----
__device__ __forceinline__ Cplx tw512(unsigned int k, bool inv) {
    Cplx z = TW512_TBL[k & 255u];
    if ((k & 256u) != 0u) { z = c_neg(z); }
    return inv ? c_conj(z) : z;
}

__device__ __forceinline__ Cplx tw256(unsigned int k, bool inv) {
    return tw512(k << 1, inv);
}

// ---- Mixed-radix register-blocked butterfly helpers (radices 2, 3, 4, 5, 7, 8) ----

__device__ __forceinline__ void bfly2(Cplx v0, Cplx v1, Cplx* out) {
    out[0] = c_add(v0, v1);
    out[1] = c_sub(v0, v1);
}

__device__ __forceinline__ void bfly3(Cplx v0, Cplx v1, Cplx v2, bool inv, Cplx* out) {
    Cplx t1 = c_add(v1, v2);
    Cplx t2 = c_sub(v1, v2);
    RealT s_abs = r_from_ds_const(8.660253882408142e-01f, 1.554362441712113e-08f, 0.86602540378443864676372317075293618);
    RealT s = inv ? s_abs : r_neg(s_abs);
    RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
    Cplx m1 = c_sub(v0, c_scale(t1, half_v));
    Cplx st2 = c_scale(t2, s);
    Cplx m2 = c_mul_i(st2);
    out[0] = c_add(v0, t1);
    out[1] = c_add(m1, m2);
    out[2] = c_sub(m1, m2);
}

__device__ __forceinline__ void bfly4(Cplx v0, Cplx v1, Cplx v2, Cplx v3, bool inv, Cplx* out) {
    Cplx t0 = c_add(v0, v2);
    Cplx t1 = c_sub(v0, v2);
    Cplx t2 = c_add(v1, v3);
    Cplx t3 = c_sub(v1, v3);
    Cplx rot = inv ? c_mul_i(t3) : c_mul_neg_i(t3);
    out[0] = c_add(t0, t2);
    out[1] = c_add(t1, rot);
    out[2] = c_sub(t0, t2);
    out[3] = c_sub(t1, rot);
}

__device__ __forceinline__ void bfly5(
    Cplx v0, Cplx v1, Cplx v2, Cplx v3, Cplx v4,
    bool inv, Cplx* out)
{
    Cplx t1 = c_add(v1, v4);
    Cplx t2 = c_add(v2, v3);
    Cplx t3 = c_sub(v1, v4);
    Cplx t4 = c_sub(v2, v3);
    RealT c1 = r_from_ds_const(3.0901700258255005e-01f, -8.20760261428946e-09f, 0.30901699437494742410229341718281906);
    RealT c2 = r_from_ds_const(-8.0901700258255005e-01f, 8.20760261428946e-09f, -0.80901699437494742410229341718281906);
    RealT s1_abs = r_from_ds_const(9.510565400123596e-01f, -2.37172060418276e-08f, 0.95105651629515357211643933337938214);
    RealT s2_abs = r_from_ds_const(5.877852439880371e-01f, 8.30443597517549e-09f, 0.58778525229247312916870595463907277);
    RealT s1 = inv ? s1_abs : r_neg(s1_abs);
    RealT s2 = inv ? s2_abs : r_neg(s2_abs);

    Cplx r1 = c_add(v0, c_add(c_scale(t1, c1), c_scale(t2, c2)));
    Cplx r2 = c_add(v0, c_add(c_scale(t1, c2), c_scale(t2, c1)));
    Cplx u1 = c_add(c_scale(t3, s1), c_scale(t4, s2));
    Cplx u2 = c_sub(c_scale(t3, s2), c_scale(t4, s1));
    Cplx i1 = c_mul_i(u1);
    Cplx i2 = c_mul_i(u2);

    out[0] = c_add(v0, c_add(t1, t2));
    out[1] = c_add(r1, i1);
    out[4] = c_sub(r1, i1);
    out[2] = c_add(r2, i2);
    out[3] = c_sub(r2, i2);
}

__device__ __forceinline__ void bfly7(
    Cplx v0, Cplx v1, Cplx v2, Cplx v3, Cplx v4, Cplx v5, Cplx v6,
    bool inv, Cplx* out)
{
    Cplx t1 = c_add(v1, v6);
    Cplx t2 = c_add(v2, v5);
    Cplx t3 = c_add(v3, v4);
    Cplx d1 = c_sub(v1, v6);
    Cplx d2 = c_sub(v2, v5);
    Cplx d3 = c_sub(v3, v4);

    RealT c1 = r_from_ds_const(6.23489797115325928e-01f, 4.74340744460732822e-09f, 0.62348980185873353052500488400423981);
    RealT c2 = r_from_ds_const(-2.22520932551986694e-01f, -1.40111566793166276e-09f, -0.22252093395631440428890256449679476);
    RealT c3 = r_from_ds_const(-9.00968849658966064e-01f, -1.82434529705233217e-08f, -0.90096886790241912623610231950744505);
    RealT s1_abs = r_from_ds_const(7.81831502914428711e-01f, -2.04463983521918635e-08f, 0.78183148246802980870844452667405775);
    RealT s2_abs = r_from_ds_const(9.74927902221679688e-01f, 9.96014382081966687e-09f, 0.97492791218182360701813168299393122);
    RealT s3_abs = r_from_ds_const(4.33883726596832275e-01f, 1.25207257894999202e-08f, 0.43388373911755812047576833284835875);
    RealT s1 = inv ? s1_abs : r_neg(s1_abs);
    RealT s2 = inv ? s2_abs : r_neg(s2_abs);
    RealT s3 = inv ? s3_abs : r_neg(s3_abs);

    Cplx r1 = c_add(v0, c_add(c_add(c_scale(t1, c1), c_scale(t2, c2)), c_scale(t3, c3)));
    Cplx r2 = c_add(v0, c_add(c_add(c_scale(t1, c2), c_scale(t2, c3)), c_scale(t3, c1)));
    Cplx r3 = c_add(v0, c_add(c_add(c_scale(t1, c3), c_scale(t2, c1)), c_scale(t3, c2)));
    Cplx u1 = c_add(c_add(c_scale(d1, s1), c_scale(d2, s2)), c_scale(d3, s3));
    Cplx u2 = c_sub(c_sub(c_scale(d1, s2), c_scale(d2, s3)), c_scale(d3, s1));
    Cplx u3 = c_add(c_sub(c_scale(d1, s3), c_scale(d2, s1)), c_scale(d3, s2));
    Cplx i1 = c_mul_i(u1);
    Cplx i2 = c_mul_i(u2);
    Cplx i3 = c_mul_i(u3);

    out[0] = c_add(v0, c_add(c_add(t1, t2), t3));
    out[1] = c_add(r1, i1);
    out[6] = c_sub(r1, i1);
    out[2] = c_add(r2, i2);
    out[5] = c_sub(r2, i2);
    out[3] = c_add(r3, i3);
    out[4] = c_sub(r3, i3);
}

__device__ __forceinline__ void bfly8(
    Cplx v0, Cplx v1, Cplx v2, Cplx v3, Cplx v4, Cplx v5, Cplx v6, Cplx v7,
    bool inv, Cplx* out)
{
    RealT sqrt1_2 = r_from_ds_const(7.07106769084930420e-01f, 1.21016174858823433e-08f, 0.70710678118654752440084436210484904);
    Cplx e[4];
    Cplx o[4];
    bfly4(v0, v2, v4, v6, inv, e);
    bfly4(v1, v3, v5, v7, inv, o);

    RealT o1r = c_re(o[1]);
    RealT o1i = c_im(o[1]);
    RealT o1_sum = r_add(o1r, o1i);
    RealT o1_diff = r_sub(o1r, o1i);
    Cplx u1 = c_make(
        r_mul(inv ? o1_diff : o1_sum, sqrt1_2),
        r_mul(inv ? o1_sum : r_neg(o1_diff), sqrt1_2));

    Cplx u2 = inv ? c_mul_i(o[2]) : c_mul_neg_i(o[2]);

    RealT o3r = c_re(o[3]);
    RealT o3i = c_im(o[3]);
    RealT o3_sum = r_add(o3r, o3i);
    RealT o3_diff = r_sub(o3r, o3i);
    RealT neg_o3_sum = r_neg(o3_sum);
    Cplx u3 = c_make(
        r_mul(inv ? neg_o3_sum : r_neg(o3_diff), sqrt1_2),
        r_mul(inv ? o3_diff : neg_o3_sum, sqrt1_2));

    out[0] = c_add(e[0], o[0]);
    out[4] = c_sub(e[0], o[0]);
    out[1] = c_add(e[1], u1);
    out[5] = c_sub(e[1], u1);
    out[2] = c_add(e[2], u2);
    out[6] = c_sub(e[2], u2);
    out[3] = c_add(e[3], u3);
    out[7] = c_sub(e[3], u3);
}

#ifdef FURRIER_IS_F32
__device__ __forceinline__ void bfly16(Cplx* v, bool inv) {
    Cplx t0[4], t1[4], t2[4], t3[4];
    bfly4(v[0], v[4], v[8],  v[12], inv, t0);
    bfly4(v[1], v[5], v[9],  v[13], inv, t1);
    bfly4(v[2], v[6], v[10], v[14], inv, t2);
    bfly4(v[3], v[7], v[11], v[15], inv, t3);

    const float c8 = 0.9238795325112867f;
    const float s8 = inv ? 0.3826834323650898f : -0.3826834323650898f;
    const float c3 = 0.3826834323650898f;
    const float s3 = inv ? 0.9238795325112867f : -0.9238795325112867f;
    const float sq = 0.7071067811865475f;
    const float sq_i = inv ? sq : -sq;

    const Cplx w1 = make_float2(c8, s8);
    const Cplx w2 = make_float2(sq, sq_i);
    const Cplx w3 = make_float2(c3, s3);
    const Cplx w6 = make_float2(-sq, sq_i);
    const Cplx w9 = make_float2(-c8, -s8);

    t1[1] = c_mul(t1[1], w1);
    t2[1] = c_mul(t2[1], w2);
    t3[1] = c_mul(t3[1], w3);

    t1[2] = c_mul(t1[2], w2);
    t2[2] = inv ? c_mul_i(t2[2]) : c_mul_neg_i(t2[2]);
    t3[2] = c_mul(t3[2], w6);

    t1[3] = c_mul(t1[3], w3);
    t2[3] = c_mul(t2[3], w6);
    t3[3] = c_mul(t3[3], w9);

    Cplx r[4];
    bfly4(t0[0], t1[0], t2[0], t3[0], inv, r);
    v[0] = r[0]; v[4] = r[1]; v[8]  = r[2]; v[12] = r[3];
    bfly4(t0[1], t1[1], t2[1], t3[1], inv, r);
    v[1] = r[0]; v[5] = r[1]; v[9]  = r[2]; v[13] = r[3];
    bfly4(t0[2], t1[2], t2[2], t3[2], inv, r);
    v[2] = r[0]; v[6] = r[1]; v[10] = r[2]; v[14] = r[3];
    bfly4(t0[3], t1[3], t2[3], t3[3], inv, r);
    v[3] = r[0]; v[7] = r[1]; v[11] = r[2]; v[15] = r[3];
}
#endif

// ---- Zero-shuffle register-blocked Stockham LDS FFT cores (ZERO ds_bpermute, 0 VGPR spills!) ----
// Each template transforms `N` elements sitting in `smem_raw[w_off .. w_off + N - 1]` in-place,
// using `N / R` cooperating threads (`lt in 0..N/R-1`). All `__syncthreads()` are unconditional!

// N = 32: 4 x 8 (8 threads/FFT, R = 4 regs)
__device__ __forceinline__ void stockham_lds_32(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
    Cplx v[4];
    #pragma unroll
    for (unsigned int e = 0u; e < 4u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 8u + lt); }
    Cplx o[4];
    bfly4(v[0], v[1], v[2], v[3], inv, o);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, o[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 4, q = 1 (4 butterflies, threads lt < 4 execute!)
    Cplx u[8];
    if (lt < 4u) {
        u[0] = lds_load(smem_raw, p_cap, w_off + lt * 8u);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            u[e] = c_mul(lds_load(smem_raw, p_cap, w_off + lt * 8u + e), tw512((e * lt) << 4, inv));
        }
        bfly8(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], inv, u);
    }
    __syncthreads();
    if (lt < 4u) {
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 4u + lt, u[e]); }
    }
    __syncthreads();
}

// N = 64: 8 x 8 (8 threads/FFT, R = 8 regs)
__device__ __forceinline__ void stockham_lds_64(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 8u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, v[e]); }
    __syncthreads();
    v[0] = lds_load(smem_raw, p_cap, w_off + lt * 8u);
    #pragma unroll
    for (unsigned int e = 1u; e < 8u; ++e) {
        v[e] = c_mul(lds_load(smem_raw, p_cap, w_off + lt * 8u + e), tw512((e * lt) << 3, inv));
    }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, v[e]); }
    __syncthreads();
}

// N = 128: FP32 uses 16 x 8 (8 thr/FFT, R=16); DS/FP64 uses 8 x 4 x 4 (16 thr/FFT, R=8, 0 spills!)
__device__ __forceinline__ void stockham_lds_128(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 8u + lt); }
    bfly16(v, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, v[e]); }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 8u + lt;
        Cplx* vp = &v[u * 8u];
        vp[0] = lds_load(smem_raw, p_cap, w_off + j * 8u);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            vp[e] = c_mul(lds_load(smem_raw, p_cap, w_off + j * 8u + e), tw512((e * j) << 2, inv));
        }
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 8u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            lds_store(smem_raw, p_cap, w_off + e * 16u + j, v[u * 8u + e]);
        }
    }
    __syncthreads();
#else
    // 16 threads/FFT: 8 x 4 x 4
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 16u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 4, m = 8, q = 4 (32 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 16u + lt;
        unsigned int j = idx >> 2;
        unsigned int lane = idx & 3u;
        unsigned int sb = w_off + j * 16u + lane;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 4u),  tw512((1u * j) << 4, inv));
        vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 8u),  tw512((2u * j) << 4, inv));
        vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 12u), tw512((3u * j) << 4, inv));
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 16u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + idx, v[u * 4u + e]); }
    }
    __syncthreads();
    // Stage 2: r = 4, m = 32, q = 1 (32 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 16u + lt;
        unsigned int sb = w_off + j * 4u;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 1u), tw512((1u * j) << 2, inv));
        vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 2u), tw512((2u * j) << 2, inv));
        vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 3u), tw512((3u * j) << 2, inv));
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 16u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + j, v[u * 4u + e]); }
    }
    __syncthreads();
#endif
}

// N = 256: FP32 uses 16 x 16 (16 thr/FFT, R=16); DS/FP64 uses 8 x 8 x 4 (32 thr/FFT, R=8, 0 spills!)
__device__ __forceinline__ void stockham_lds_256(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 16u + lt); }
    bfly16(v, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    __syncthreads();
    v[0] = lds_load(smem_raw, p_cap, w_off + lt * 16u);
    #pragma unroll
    for (unsigned int e = 1u; e < 16u; ++e) {
        v[e] = c_mul(lds_load(smem_raw, p_cap, w_off + lt * 16u + e), tw512((e * lt) << 1, inv));
    }
    bfly16(v, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    __syncthreads();
#else
    // 32 threads/FFT: 8 x 8 x 4
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 32u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 8, q = 4 (32 butterflies -> 1 per thread)
    {
        unsigned int j = lt >> 2;
        unsigned int lane = lt & 3u;
        unsigned int sb = w_off + j * 32u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 4u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + lt, v[e]); }
    __syncthreads();
    // Stage 2: r = 4, m = 64, q = 1 (64 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 32u + lt;
        unsigned int sb = w_off + j * 4u;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 1u), tw512((1u * j) << 1, inv));
        vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 2u), tw512((2u * j) << 1, inv));
        vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 3u), tw512((3u * j) << 1, inv));
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 32u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + j, v[u * 4u + e]); }
    }
    __syncthreads();
#endif
}

// N = 512: 8 x 8 x 8 (64 threads/FFT, R = 8 regs, ZERO global twiddles via TW512_TBL!)
__device__ __forceinline__ void stockham_lds_512(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 64u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 8, q = 8
    {
        unsigned int j = lt >> 3;
        unsigned int lane = lt & 7u;
        unsigned int sb = w_off + j * 64u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 8u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    __syncthreads();
    // Stage 2: r = 8, m = 64, q = 1
    {
        unsigned int sb = w_off + lt * 8u;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), tw512(e * lt, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    __syncthreads();
}

// N = 1024: FP32 uses 16 x 8 x 8 (64 thr/FFT, tw = 7*128); DS/FP64 uses 8 x 8 x 4 x 4 (128 thr/FFT, tw = 3*256)
__device__ __forceinline__ void stockham_lds_1024(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt,
    const Cplx* tw_final, bool inv)
{
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 64u + lt); }
    bfly16(v, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 16, q = 8 (128 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 64u + lt;
        unsigned int j = idx >> 3;
        unsigned int lane = idx & 7u;
        unsigned int sb = w_off + j * 64u + lane;
        Cplx* vp = &v[u * 8u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 8u), tw512((e * j) << 2, inv));
        }
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 64u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + idx, v[u * 8u + e]); }
    }
    __syncthreads();
    // Stage 2: r = 8, m = 128, q = 1 (128 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 64u + lt;
        unsigned int sb = w_off + j * 8u;
        Cplx* vp = &v[u * 8u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            Cplx w = tw_final[(e - 1u) * 128u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 64u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + j, v[u * 8u + e]); }
    }
    __syncthreads();
#else
    // 128 threads/FFT: 8 x 8 x 4 x 4
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 128u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 8, q = 16
    {
        unsigned int j = lt >> 4;
        unsigned int lane = lt & 15u;
        unsigned int sb = w_off + j * 128u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 16u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + lt, v[e]); }
    __syncthreads();
    // Stage 2: r = 4, m = 64, q = 4 (256 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 128u + lt;
        unsigned int j = idx >> 2;
        unsigned int lane = idx & 3u;
        unsigned int sb = w_off + j * 16u + lane;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 4u),  tw512((1u * j) << 1, inv));
        vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 8u),  tw512((2u * j) << 1, inv));
        vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 12u), tw512((3u * j) << 1, inv));
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 128u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + idx, v[u * 4u + e]); }
    }
    __syncthreads();
    // Stage 3: r = 4, m = 256, q = 1 (256 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 128u + lt;
        unsigned int sb = w_off + j * 4u;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 4u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 128u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + j, v[u * 4u + e]); }
    }
    __syncthreads();
#endif
}

// N = 2048: FP32 uses 16 x 16 x 8 (128 thr/FFT, tw = 7*256); DS/FP64 uses 8 x 8 x 8 x 4 (256 thr/FFT, tw = 3*512)
__device__ __forceinline__ void stockham_lds_2048(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt,
    const Cplx* tw_final, bool inv)
{
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 128u + lt); }
    bfly16(v, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 16, m = 16, q = 8 (128 butterflies -> 1 per thread)
    {
        unsigned int j = lt >> 3;
        unsigned int lane = lt & 7u;
        unsigned int sb = w_off + j * 128u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 8u), tw512((e * j) << 1, inv));
        }
        bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + lt, v[e]); }
    __syncthreads();
    // Stage 2: r = 8, m = 256, q = 1 (256 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 128u + lt;
        unsigned int sb = w_off + j * 8u;
        Cplx* vp = &v[u * 8u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 128u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + j, v[u * 8u + e]); }
    }
    __syncthreads();
#else
    // 256 threads/FFT: 8 x 8 x 8 x 4 (Stage 2 uses TW512_TBL! Only Stage 3 uses tw_final[3*512]!)
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 256u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 8, q = 32
    {
        unsigned int j = lt >> 5;
        unsigned int lane = lt & 31u;
        unsigned int sb = w_off + j * 256u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 32u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + lt, v[e]); }
    __syncthreads();
    // Stage 2: r = 8, m = 64, q = 4 (rm = 512 -> TW512_TBL!)
    {
        unsigned int j = lt >> 2;
        unsigned int lane = lt & 3u;
        unsigned int sb = w_off + j * 32u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 4u), tw512(e * j, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + lt, v[e]); }
    __syncthreads();
    // Stage 3: r = 4, m = 512, q = 1 (512 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 256u + lt;
        unsigned int sb = w_off + j * 4u;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 4u; ++e) {
            Cplx w = tw_final[(e - 1u) * 512u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 256u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 512u + j, v[u * 4u + e]); }
    }
    __syncthreads();
#endif
}

#ifdef FURRIER_IS_F32
// N = 4096: FP32 16 x 16 x 16 (256 thr/FFT, tw_final = 15 * 256)
__device__ __forceinline__ void stockham_lds_4096(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt,
    const Cplx* tw_final, bool inv)
{
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 256u + lt); }
    bfly16(v, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 16, m = 16, q = 16
    {
        unsigned int j = lt >> 4;
        unsigned int lane = lt & 15u;
        unsigned int sb = w_off + j * 256u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 16u), tw512((e * j) << 1, inv));
        }
        bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + lt, v[e]); }
    __syncthreads();
    // Stage 2: r = 16, m = 256, q = 1
    {
        unsigned int sb = w_off + lt * 16u;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + lt];
            if (inv) { w = c_conj(w); }
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + lt, v[e]); }
    __syncthreads();
}
#endif

// ---- RDNA 4 wave32 intra-wavefront radix-4x8 butterfly (used for N = 32 zero-LDS kernel) ----
// Unified single-add butterflies (zero add/sub SIMT divergence) + 1 c_mul total per 16/32-pt FFT!

// Two independent in-order 16-point radix-4x4 FFTs inside one wave32 (lanes 0..15 and 16..31).
__device__ __forceinline__ Cplx wave32_fft16(Cplx x, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int l16 = lane & 15u;
    unsigned int base16 = lane & 16u;
    // Radix-4 across bits 3,2 (zero c_mul)
    {
        Cplx o = c_shfl_xor(x, 8);
        bool hi = (l16 & 8u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
        if ((l16 & 12u) == 12u) { x = inv ? c_mul_i(x) : c_mul_neg_i(x); }
    }
    {
        Cplx o = c_shfl_xor(x, 4);
        bool hi = (l16 & 4u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
    }
    // Single W_16^{k1 * n2} twiddle multiply
    {
        unsigned int k1 = ((l16 >> 3) & 1u) | ((l16 >> 1) & 2u);
        unsigned int n2 = l16 & 3u;
        x = c_mul(x, tw256((k1 * n2) << 4, inv));
    }
    // Radix-4 across bits 1,0 (zero c_mul)
    {
        Cplx o = c_shfl_xor(x, 2);
        bool hi = (l16 & 2u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
        if ((l16 & 3u) == 3u) { x = inv ? c_mul_i(x) : c_mul_neg_i(x); }
    }
    {
        Cplx o = c_shfl_xor(x, 1);
        bool hi = (l16 & 1u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
    }
    unsigned int rev4 =
        ((l16 & 1u) << 3) | ((l16 & 2u) << 1) | ((l16 & 4u) >> 1) | ((l16 & 8u) >> 3);
    return c_shfl(x, (int)(base16 | rev4));
}

// Complete in-order 32-point radix-4x8 FFT inside one wave32 (5 __shfl_xor + 1 __shfl, ONLY 1 c_mul!).
__device__ __forceinline__ Cplx wave32_fft32(Cplx x, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    // Radix-4 across bits 4,3 (zero c_mul)
    {
        Cplx o = c_shfl_xor(x, 16);
        bool hi = (lane & 16u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
        if ((lane & 24u) == 24u) { x = inv ? c_mul_i(x) : c_mul_neg_i(x); }
    }
    {
        Cplx o = c_shfl_xor(x, 8);
        bool hi = (lane & 8u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
    }
    // Single W_32^{k1 * n2} twiddle multiply
    {
        unsigned int k1 = ((lane >> 4) & 1u) | ((lane >> 2) & 2u);
        unsigned int n2 = lane & 7u;
        x = c_mul(x, tw256((k1 * n2) << 3, inv));
    }
    // Radix-8 across bits 2,1,0 (ONLY 2 scalar sqrt(1/2) muls, ZERO full c_mul!)
    {
        Cplx o = c_shfl_xor(x, 4);
        bool hi = (lane & 4u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
        if ((lane & 5u) == 5u) {
            RealT sqrt1_2 = r_from_ds_const(
                7.07106769084930420e-01f, 1.21016174858823433e-08f,
                0.70710678118654752440084436210484904);
            RealT xr = c_re(x);
            RealT xi = c_im(x);
            RealT s = r_add(xr, xi);
            RealT d = r_sub(xr, xi);
            bool is3 = (lane & 2u) != 0u;
            RealT nr = !is3 ? (inv ? d : s) : (inv ? r_neg(s) : r_neg(d));
            RealT ni = !is3 ? (inv ? s : r_neg(d)) : (inv ? d : r_neg(s));
            x = c_make(r_mul(nr, sqrt1_2), r_mul(ni, sqrt1_2));
        } else if ((lane & 7u) == 6u) {
            x = inv ? c_mul_i(x) : c_mul_neg_i(x);
        }
    }
    {
        Cplx o = c_shfl_xor(x, 2);
        bool hi = (lane & 2u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
        if ((lane & 3u) == 3u) { x = inv ? c_mul_i(x) : c_mul_neg_i(x); }
    }
    {
        Cplx o = c_shfl_xor(x, 1);
        bool hi = (lane & 1u) != 0u;
        x = c_add(hi ? o : x, hi ? c_neg(x) : o);
    }
    unsigned int rev5 =
        ((lane & 1u) << 4) | ((lane & 2u) << 2) | (lane & 4u) | ((lane & 8u) >> 2) | ((lane & 16u) >> 4);
    return c_shfl(x, (int)rev5);
}

// In-register length-64/128/256 FFT across one wave32:
// Input:  v[e] = x[lane * E + e]  (e = 0..E-1)
// Output: v[k_hi] = X[k_hi * 32 + lane] (unit-stride coalesced across lanes!)
template<unsigned int M>
__device__ __forceinline__ void wave32_fft_pow2(Cplx* v, bool inv);

template<>
__device__ __forceinline__ void wave32_fft_pow2<32u>(Cplx* v, bool inv) {
    v[0] = wave32_fft32(v[0], inv);
}

template<>
__device__ __forceinline__ void wave32_fft_pow2<64u>(Cplx* v, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    v[0] = wave32_fft32(v[0], inv);
    v[1] = wave32_fft32(v[1], inv);
    v[1] = c_mul(v[1], tw256(lane << 2, inv));
    Cplx a = v[0];
    Cplx b = v[1];
    v[0] = c_add(a, b);
    v[1] = c_sub(a, b);
}

template<>
__device__ __forceinline__ void wave32_fft_pow2<128u>(Cplx* v, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    v[0] = wave32_fft32(v[0], inv);
    v[1] = wave32_fft32(v[1], inv);
    v[2] = wave32_fft32(v[2], inv);
    v[3] = wave32_fft32(v[3], inv);
    v[1] = c_mul(v[1], tw256(lane << 1, inv));
    v[2] = c_mul(v[2], tw256(lane << 2, inv));
    v[3] = c_mul(v[3], tw256((3u * lane) << 1, inv));
    Cplx t0 = c_add(v[0], v[2]);
    Cplx t1 = c_sub(v[0], v[2]);
    Cplx t2 = c_add(v[1], v[3]);
    Cplx t3 = c_sub(v[1], v[3]);
    Cplx rot = inv ? c_mul_i(t3) : c_mul_neg_i(t3);
    v[0] = c_add(t0, t2);
    v[1] = c_add(t1, rot);
    v[2] = c_sub(t0, t2);
    v[3] = c_sub(t1, rot);
}

template<>
__device__ __forceinline__ void wave32_fft_pow2<256u>(Cplx* v, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
#ifndef FURRIER_IS_DS
    #pragma unroll
#endif
    for (unsigned int e = 0u; e < 8u; ++e) {
        v[e] = wave32_fft32(v[e], inv);
    }
#ifndef FURRIER_IS_DS
    #pragma unroll
#endif
    for (unsigned int e = 1u; e < 8u; ++e) {
        v[e] = c_mul(v[e], tw256(e * lane, inv));
    }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
}

// ---- Zero-shuffle Stockham 1D FFT kernels (N = 32..4096) with __launch_bounds__ ----

extern "C" __global__ __launch_bounds__(256)
void fft_w32_32(Cplx* data, Wave32FftParams p) {
    unsigned int wid = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int waves_per_blk = blockDim.x >> 5;
    unsigned int bid = blockIdx.x * waves_per_blk + wid;
    if (bid >= p.batch) { return; }
    unsigned int idx = bid * 32u + lane;
    Cplx x = wave32_fft32(data[idx], p.inverse != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    data[idx] = c_scale(x, s);
}

// N = 64: 8 x 8 (1 barrier, 0 shuffles, 0 global twiddles!)
// FP32: 32 FFTs / 256-thr blk; DS/FP64: 16 FFTs / 128-thr blk
#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_64(Cplx* data, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int ffts_per_blk = blockDim.x >> 3;
    unsigned int bid = blockIdx.x * ffts_per_blk + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * 64u;
    bool inv = (p.inverse != 0u);

    Cplx v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 64u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 8u + lt]; }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, v[e]); }
    }
    __syncthreads();

    if (bid < p.batch) {
        unsigned int base = bid * 64u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        v[0] = lds_load(smem_raw, p_cap, w_off + lt * 8u);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, w_off + lt * 8u + e), tw512((e * lt) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 8u + lt] = c_scale(v[e], s); }
    }
}

// N = 128: FP32 16 x 8 (16 FFTs / 128-thr blk, 1 barrier!); DS/FP64 8 x 4 x 4 (8 FFTs / 128-thr blk, 0 spills!)
extern "C" __global__ __launch_bounds__(128)
void fft_w32_128(Cplx* data, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_IS_F32
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 16u + fid;
    unsigned int w_off = fid * 128u;
    Cplx v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 8u + lt]; }
        bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 8u + lt;
            Cplx* vp = &v[u * 8u];
            vp[0] = lds_load(smem_raw, p_cap, w_off + j * 8u);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                vp[e] = c_mul(lds_load(smem_raw, p_cap, w_off + j * 8u + e), tw512((e * j) << 2, inv));
            }
            bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 16u + j] = c_scale(vp[e], s); }
        }
    }
#else
    unsigned int fid = tid >> 4;
    unsigned int lt = tid & 15u;
    unsigned int bid = blockIdx.x * 8u + fid;
    unsigned int w_off = fid * 128u;
    Cplx v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 16u + lt]; }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int idx = u * 16u + lt;
            unsigned int j = idx >> 2;
            unsigned int lane = idx & 3u;
            unsigned int sb = w_off + j * 16u + lane;
            Cplx* vp = &v[u * 4u];
            vp[0] = lds_load(smem_raw, p_cap, sb);
            vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 4u),  tw512((1u * j) << 4, inv));
            vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 8u),  tw512((2u * j) << 4, inv));
            vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 12u), tw512((3u * j) << 4, inv));
            bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int idx = u * 16u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + idx, v[u * 4u + e]); }
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 16u + lt;
            unsigned int sb = w_off + j * 4u;
            Cplx* vp = &v[u * 4u];
            vp[0] = lds_load(smem_raw, p_cap, sb);
            vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 1u), tw512((1u * j) << 2, inv));
            vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 2u), tw512((2u * j) << 2, inv));
            vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 3u), tw512((3u * j) << 2, inv));
            bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 32u + j] = c_scale(vp[e], s); }
        }
    }
#endif
}

// N = 256: FP32 16 x 16 (8 FFTs / 128-thr blk, 1 barrier!); DS/FP64 8 x 8 x 4 (4 FFTs / 128-thr blk, 0 spills!)
extern "C" __global__ __launch_bounds__(128)
void fft_w32_256(Cplx* data, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_IS_F32
    unsigned int fid = tid >> 4;
    unsigned int lt = tid & 15u;
    unsigned int bid = blockIdx.x * 8u + fid;
    unsigned int w_off = fid * 256u;
    Cplx v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 16u + lt]; }
        bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        v[0] = lds_load(smem_raw, p_cap, w_off + lt * 16u);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, w_off + lt * 16u + e), tw512((e * lt) << 1, inv));
        }
        bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 16u + lt] = c_scale(v[e], s); }
    }
#else
    unsigned int fid = tid >> 5;
    unsigned int lt = tid & 31u;
    unsigned int bid = blockIdx.x * 4u + fid;
    unsigned int w_off = fid * 256u;
    Cplx v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 32u + lt]; }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int j = lt >> 2;
        unsigned int lane = lt & 3u;
        unsigned int sb = w_off + j * 32u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 4u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 32u + lt;
            unsigned int sb = w_off + j * 4u;
            Cplx* vp = &v[u * 4u];
            vp[0] = lds_load(smem_raw, p_cap, sb);
            vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 1u), tw512((1u * j) << 1, inv));
            vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 2u), tw512((2u * j) << 1, inv));
            vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 3u), tw512((3u * j) << 1, inv));
            bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 64u + j] = c_scale(vp[e], s); }
        }
    }
#endif
}

// N = 512: 8 x 8 x 8 (FP32: 4 FFTs / 256-thr blk; DS/FP64: 2 FFTs / 128-thr blk; ZERO global twiddles!)
#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_512(Cplx* data, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int ffts_per_blk = blockDim.x >> 6;
    unsigned int bid = blockIdx.x * ffts_per_blk + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * 512u;
    bool inv = (p.inverse != 0u);

    Cplx v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 512u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 64u + lt]; }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int j = lt >> 3;
        unsigned int lane = lt & 7u;
        unsigned int sb = w_off + j * 64u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 8u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 512u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        unsigned int sb = w_off + lt * 8u;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), tw512(e * lt, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 64u + lt] = c_scale(v[e], s); }
    }
}

// N = 1024: FP32 16 x 8 x 8 (2 FFTs / 128-thr blk, 3 barriers!); DS/FP64 8 x 8 x 4 x 4 (1 FFT / 128-thr blk, 0 spills!)
extern "C" __global__ __launch_bounds__(128)
void fft_w32_1024(Cplx* data, const Cplx* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_IS_F32
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int bid = blockIdx.x * 2u + fid;
    unsigned int w_off = fid * 1024u;
    Cplx v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 1024u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 64u + lt]; }
        bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int idx = u * 64u + lt;
            unsigned int j = idx >> 3;
            unsigned int lane = idx & 7u;
            unsigned int sb = w_off + j * 64u + lane;
            Cplx* vp = &v[u * 8u];
            vp[0] = lds_load(smem_raw, p_cap, sb);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 8u), tw512((e * j) << 2, inv));
            }
            bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int idx = u * 64u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 128u + idx, v[u * 8u + e]); }
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 1024u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 64u + lt;
            unsigned int sb = w_off + j * 8u;
            Cplx* vp = &v[u * 8u];
            vp[0] = lds_load(smem_raw, p_cap, sb);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                Cplx w = tw_final[(e - 1u) * 128u + j];
                if (inv) { w = c_conj(w); }
                vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
            }
            bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 128u + j] = c_scale(vp[e], s); }
        }
    }
#else
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int base = bid * 1024u;
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 128u + tid]; }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, e * 128u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int j = tid >> 4;
        unsigned int lane = tid & 15u;
        unsigned int sb = j * 128u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 16u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, e * 128u + tid, v[e]); }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 128u + tid;
        unsigned int j = idx >> 2;
        unsigned int lane = idx & 3u;
        unsigned int sb = j * 16u + lane;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        vp[1] = c_mul(lds_load(smem_raw, p_cap, sb + 4u),  tw512((1u * j) << 1, inv));
        vp[2] = c_mul(lds_load(smem_raw, p_cap, sb + 8u),  tw512((2u * j) << 1, inv));
        vp[3] = c_mul(lds_load(smem_raw, p_cap, sb + 12u), tw512((3u * j) << 1, inv));
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 128u + tid;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, e * 256u + idx, v[u * 4u + e]); }
    }
    __syncthreads();
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 128u + tid;
        unsigned int sb = j * 4u;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 4u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 256u + j] = c_scale(vp[e], s); }
    }
#endif
}

// N = 2048: FP32 16 x 16 x 8 (1 FFT / 128-thr blk); DS/FP64 8 x 8 x 8 x 4 (1 FFT / 256-thr blk)
#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(128)
#else
extern "C" __global__ __launch_bounds__(256)
#endif
void fft_w32_2048(Cplx* data, const Cplx* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    unsigned int base = bid * 2048u;
    bool inv = (p.inverse != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 128u + tid]; }
    bfly16(v, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, e * 128u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int j = tid >> 3;
        unsigned int lane = tid & 7u;
        unsigned int sb = j * 128u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 8u), tw512((e * j) << 1, inv));
        }
        bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, e * 128u + tid, v[e]); }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 128u + tid;
        unsigned int sb = j * 8u;
        Cplx* vp = &v[u * 8u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 256u + j] = c_scale(vp[e], s); }
    }
#else
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 256u + tid]; }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, e * 256u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int j = tid >> 5;
        unsigned int lane = tid & 31u;
        unsigned int sb = j * 256u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 32u), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, e * 256u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int j = tid >> 2;
        unsigned int lane = tid & 3u;
        unsigned int sb = j * 32u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 4u), tw512(e * j, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, e * 256u + tid, v[e]); }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 256u + tid;
        unsigned int sb = j * 4u;
        Cplx* vp = &v[u * 4u];
        vp[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 4u; ++e) {
            Cplx w = tw_final[(e - 1u) * 512u + j];
            if (inv) { w = c_conj(w); }
            vp[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 512u + j] = c_scale(vp[e], s); }
    }
#endif
}

#ifdef FURRIER_IS_F32
// N = 4096 FP32: 16 x 16 x 16 (1 FFT / 256-thr blk, ONLY 3 barriers, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_w32_4096(Cplx* data, const Cplx* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    unsigned int base = bid * 4096u;
    bool inv = (p.inverse != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);

    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 256u + tid]; }
    bfly16(v, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, e * 256u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int j = tid >> 4;
        unsigned int lane = tid & 15u;
        unsigned int sb = j * 256u + lane;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e * 16u), tw512((e * j) << 1, inv));
        }
        bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, e * 256u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int sb = tid * 16u;
        v[0] = lds_load(smem_raw, p_cap, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + tid];
            if (inv) { w = c_conj(w); }
            v[e] = c_mul(lds_load(smem_raw, p_cap, sb + e), w);
        }
        bfly16(v, inv);
    }
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 256u + tid] = c_scale(v[e], s); }
}

// Strict bijection on [0, 8192) eliminating bank conflicts for strides 1, 32, and q=4 with ZERO padding (exact 64 KiB LDS!).
__device__ __forceinline__ unsigned int swz8192(unsigned int i) {
    return i ^ (((i >> 5) & 7u) << 2) ^ ((i >> 8) & 3u);
}

// N = 8192 FP32 single-pass in exact 64 KiB SoA LDS: 16 x 16 x 8 x 4 (1 FFT / 512-thr blk, ZERO global scratch!)
// tw_final packs Stage 2 [0..1792) (W_2048) and Stage 3 [1792..7936) (W_8192).
extern "C" __global__ __launch_bounds__(512)
void fft_w32_8192(Cplx* data, const Cplx* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int base = bid * 8192u;
    bool inv = (p.inverse != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    float* sr = reinterpret_cast<float*>(smem_raw);
    float* si = sr + 8192u;

    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 512u + tid]; }
    bfly16(v, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        unsigned int idx = swz8192(e * 512u + tid);
        sr[idx] = v[e].x;
        si[idx] = v[e].y;
    }
    __syncthreads();
    // Stage 1: r = 16, m = 16, q = 32
    {
        unsigned int j = tid >> 5;
        unsigned int lane = tid & 31u;
        unsigned int sb = j * 512u + lane;
        unsigned int i0 = swz8192(sb);
        v[0] = make_float2(sr[i0], si[i0]);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            unsigned int ie = swz8192(sb + e * 32u);
            v[e] = c_mul(make_float2(sr[ie], si[ie]), tw512((e * j) << 1, inv));
        }
        bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        unsigned int idx = swz8192(e * 512u + tid);
        sr[idx] = v[e].x;
        si[idx] = v[e].y;
    }
    __syncthreads();
    // Stage 2: r = 8, m = 256, q = 4 (1024 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 512u + tid;
        unsigned int j = idx >> 2;
        unsigned int lane = idx & 3u;
        unsigned int sb = j * 32u + lane;
        Cplx* vp = &v[u * 8u];
        unsigned int i0 = swz8192(sb);
        vp[0] = make_float2(sr[i0], si[i0]);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            Cplx w = tw_final[(e - 1u) * 256u + j];
            if (inv) { w = c_conj(w); }
            unsigned int ie = swz8192(sb + e * 4u);
            vp[e] = c_mul(make_float2(sr[ie], si[ie]), w);
        }
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 512u + tid;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            unsigned int d = swz8192(e * 1024u + idx);
            sr[d] = v[u * 8u + e].x;
            si[d] = v[u * 8u + e].y;
        }
    }
    __syncthreads();
    // Stage 3: r = 4, m = 2048, q = 1 (2048 butterflies -> 4 per thread)
    const Cplx* tw_s3 = tw_final + 1792u;
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        unsigned int j = u * 512u + tid;
        unsigned int sb = j * 4u;
        Cplx* vp = &v[u * 4u];
        unsigned int i0 = swz8192(sb);
        vp[0] = make_float2(sr[i0], si[i0]);
        #pragma unroll
        for (unsigned int e = 1u; e < 4u; ++e) {
            Cplx w = tw_s3[(e - 1u) * 2048u + j];
            if (inv) { w = c_conj(w); }
            unsigned int ie = swz8192(sb + e);
            vp[e] = c_mul(make_float2(sr[ie], si[ie]), w);
        }
        bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 2048u + j] = c_scale(vp[e], s); }
    }
}
#endif

// ---- Fused single-pass even RFFT / IRFFT using zero-shuffle Stockham LDS (H = 32..4096) ----

template<unsigned int H>
__device__ __forceinline__ void stockham_lds_dispatch(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt,
    const Cplx* fft_tw, bool inv)
{
    if constexpr (H == 32u) {
        stockham_lds_32(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 64u) {
        stockham_lds_64(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 128u) {
        stockham_lds_128(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 256u) {
        stockham_lds_256(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 512u) {
        stockham_lds_512(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 1024u) {
        stockham_lds_1024(smem_raw, p_cap, w_off, lt, fft_tw, inv);
    } else if constexpr (H == 2048u) {
        stockham_lds_2048(smem_raw, p_cap, w_off, lt, fft_tw, inv);
    }
#ifdef FURRIER_IS_F32
    else if constexpr (H == 4096u) {
        stockham_lds_4096(smem_raw, p_cap, w_off, lt, fft_tw, inv);
    }
#endif
}

template<unsigned int H, unsigned int THRS_PER_FFT, unsigned int FFTS_PER_BLK>
__device__ __forceinline__ void rfft_even_stockham_entry(
    const Cplx* real_as_cplx,
    Cplx* spec_out,
    const Cplx* fft_twiddles,
    const Cplx* half_twiddles,
    RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    unsigned int bid = blockIdx.x * FFTS_PER_BLK + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * H;

    if (bid < p.batch) {
        unsigned int in_base = bid * H;
        #pragma unroll
        for (unsigned int i = lt; i < H; i += THRS_PER_FFT) {
            lds_store(smem_raw, p_cap, w_off + i, real_as_cplx[in_base + i]);
        }
    }
    __syncthreads();

    stockham_lds_dispatch<H>(smem_raw, p_cap, w_off, lt, fft_twiddles, false);

    if (bid < p.batch) {
        unsigned int out_base = bid * (H + 1u);
        RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
        #pragma unroll
        for (unsigned int k = lt; k <= H; k += THRS_PER_FFT) {
            if (k == 0u) {
                Cplx z0 = lds_load(smem_raw, p_cap, w_off);
                spec_out[out_base] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
            } else if (k == H) {
                Cplx z0 = lds_load(smem_raw, p_cap, w_off);
                spec_out[out_base + H] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
            } else {
                Cplx a = lds_load(smem_raw, p_cap, w_off + k);
                Cplx bval = c_conj(lds_load(smem_raw, p_cap, w_off + (H - k)));
                Cplx even_part = c_scale(c_add(a, bval), half_v);
                RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
                RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
                Cplx odd_part = c_make(odd_re, odd_im);
                spec_out[out_base + k] = c_add(even_part, c_mul(odd_part, half_twiddles[k]));
            }
        }
    }
}

template<unsigned int H, unsigned int THRS_PER_FFT, unsigned int FFTS_PER_BLK>
__device__ __forceinline__ void irfft_even_stockham_entry(
    const Cplx* spec_in,
    Cplx* real_as_cplx_out,
    const Cplx* fft_twiddles,
    const Cplx* half_twiddles,
    RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    unsigned int bid = blockIdx.x * FFTS_PER_BLK + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * H;

    if (bid < p.batch) {
        unsigned int sbase = bid * (H + 1u);
        #pragma unroll
        for (unsigned int k = lt; k < H; k += THRS_PER_FFT) {
            Cplx z;
            if (k == 0u) {
                RealT dc = c_re(spec_in[sbase]);
                RealT nyq = c_re(spec_in[sbase + H]);
                z = c_make(r_add(dc, nyq), r_sub(dc, nyq));
            } else {
                Cplx a = spec_in[sbase + k];
                Cplx bval = c_conj(spec_in[sbase + (H - k)]);
                Cplx sum = c_add(a, bval);
                Cplx diff = c_sub(a, bval);
                Cplx rot = c_mul(diff, c_conj(half_twiddles[k]));
                z = c_make(r_sub(c_re(sum), c_im(rot)), r_add(c_im(sum), c_re(rot)));
            }
            lds_store(smem_raw, p_cap, w_off + k, z);
        }
    }
    __syncthreads();

    stockham_lds_dispatch<H>(smem_raw, p_cap, w_off, lt, fft_twiddles, true);

    if (bid < p.batch) {
        unsigned int obase = bid * H;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int i = lt; i < H; i += THRS_PER_FFT) {
            real_as_cplx_out[obase + i] = c_scale(lds_load(smem_raw, p_cap, w_off + i), s);
        }
    }
}

#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_32(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<32u, 8u, 32u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_64(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<64u, 8u, 32u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_128(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<128u, 8u, 16u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_256(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<256u, 16u, 8u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_512(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<512u, 64u, 4u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_1024(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<1024u, 64u, 2u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_2048(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<2048u, 128u, 1u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_4096(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<4096u, 256u, 1u>(r, s, f, h, p); }

extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_32(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<32u, 8u, 32u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_64(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<64u, 8u, 32u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_128(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<128u, 8u, 16u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_256(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<256u, 16u, 8u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_512(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<512u, 64u, 4u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_1024(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<1024u, 64u, 2u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_2048(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<2048u, 128u, 1u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_4096(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<4096u, 256u, 1u>(s, r, f, h, p); }
#else
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_32(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<32u, 8u, 16u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_64(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<64u, 8u, 16u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_128(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<128u, 16u, 8u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_256(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<256u, 32u, 4u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_512(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<512u, 64u, 2u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_1024(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<1024u, 128u, 1u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_2048(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<2048u, 256u, 1u>(r, s, f, h, p); }

extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_32(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<32u, 8u, 16u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_64(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<64u, 8u, 16u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_128(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<128u, 16u, 8u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_256(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<256u, 32u, 4u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_512(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<512u, 64u, 2u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_1024(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<1024u, 128u, 1u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_2048(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<2048u, 256u, 1u>(s, r, f, h, p); }
#endif

// ---- Zero-shuffle 2-Pass Fused 4-Step (4096..262144) & 3-Pass 3D-Factored (512K..4M) ----

template<unsigned int N1, unsigned int TILE_T, unsigned int THRS_PER_FFT, unsigned int BLK_X>
__device__ __forceinline__ void fft_fs_pass1_impl(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, FourStepPassParams p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int FFTS_PER_PASS = BLK_X / THRS_PER_FFT;
    constexpr unsigned int PASSES = TILE_T / FFTS_PER_PASS;
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int c0 = blockIdx.x * TILE_T;
    unsigned int n2_len = p.n2;
    unsigned int base = b * (N1 * n2_len);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;

    #pragma unroll
    for (unsigned int idx = tid; idx < N1 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = c0 + c;
        Cplx val = (col < n2_len) ? src[base + r * n2_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * N1 + r, val);
    }
    __syncthreads();

    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    bool inv = (p.inverse != 0u);
    #pragma unroll
    for (unsigned int pass = 0u; pass < PASSES; ++pass) {
        unsigned int c = pass * FFTS_PER_PASS + fid;
        stockham_lds_dispatch<N1>(smem_raw, p_cap, c * N1, lt, nullptr, inv);
    }

    // Coalesced transposed write: dst[base + (c0 + c) * N1 + k1]
    #pragma unroll
    for (unsigned int idx = tid; idx < N1 * TILE_T; idx += BLK_X) {
        unsigned int c = idx / N1;
        unsigned int k1 = idx - c * N1;
        unsigned int col = c0 + c;
        if (col < n2_len) {
            Cplx w = twiddles[col * N1 + k1];
            if (inv) { w = c_conj(w); }
            dst[base + col * N1 + k1] = c_mul(lds_load(smem_raw, p_cap, c * N1 + k1), w);
        }
    }
}

// Column FFT pass (also supports in-place src == dst for zero-transpose 2D/3D & 3-step Pass 3!)
template<unsigned int N2, unsigned int TILE_T, unsigned int THRS_PER_FFT, unsigned int BLK_X>
__device__ __forceinline__ void fft_fs_pass2_impl(
    const Cplx* src, Cplx* dst, FourStepPassParams p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int FFTS_PER_PASS = BLK_X / THRS_PER_FFT;
    constexpr unsigned int PASSES = TILE_T / FFTS_PER_PASS;
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int k0 = blockIdx.x * TILE_T;
    unsigned int n1_len = p.n1;
    unsigned int base = b * (n1_len * N2);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;

    #pragma unroll
    for (unsigned int idx = tid; idx < N2 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = k0 + c;
        Cplx val = (col < n1_len) ? src[base + r * n1_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * N2 + r, val);
    }
    __syncthreads();

    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    bool inv = (p.inverse != 0u);
    #pragma unroll
    for (unsigned int pass = 0u; pass < PASSES; ++pass) {
        unsigned int c = pass * FFTS_PER_PASS + fid;
        stockham_lds_dispatch<N2>(smem_raw, p_cap, c * N2, lt, nullptr, inv);
    }

    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int idx = tid; idx < N2 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = k0 + c;
        if (col < n1_len) {
            Cplx v = lds_load(smem_raw, p_cap, c * N2 + r);
            dst[base + r * n1_len + col] = do_scale ? c_scale(v, s) : v;
        }
    }
}

// 3-Step Pass 1: src[b, N1, N2*N3] -> FFT(N1) * tw_a[i2*N1 + k1] * tw_b[i3*N1 + k1] -> dst[b, N2*N3, N1]
template<unsigned int N1, unsigned int TILE_T, unsigned int THRS_PER_FFT, unsigned int BLK_X>
__device__ __forceinline__ void fft_3step_p1_impl(
    const Cplx* src, Cplx* dst, const Cplx* tw_a, const Cplx* tw_b, ThreeStepP1Params p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int FFTS_PER_PASS = BLK_X / THRS_PER_FFT;
    constexpr unsigned int PASSES = TILE_T / FFTS_PER_PASS;
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n23 = p.n2 * p.n3;
    unsigned int c0 = blockIdx.x * TILE_T;
    unsigned int base = b * (N1 * n23);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;

    #pragma unroll
    for (unsigned int idx = tid; idx < N1 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = c0 + c;
        Cplx val = (col < n23) ? src[base + r * n23 + col] : c_zero();
        lds_store(smem_raw, p_cap, c * N1 + r, val);
    }
    __syncthreads();

    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    bool inv = (p.inverse != 0u);
    #pragma unroll
    for (unsigned int pass = 0u; pass < PASSES; ++pass) {
        unsigned int c = pass * FFTS_PER_PASS + fid;
        stockham_lds_dispatch<N1>(smem_raw, p_cap, c * N1, lt, nullptr, inv);
    }

    #pragma unroll
    for (unsigned int idx = tid; idx < N1 * TILE_T; idx += BLK_X) {
        unsigned int c = idx / N1;
        unsigned int k1 = idx - c * N1;
        unsigned int col = c0 + c;
        if (col < n23) {
            unsigned int i2 = col / p.n3;
            unsigned int i3 = col - i2 * p.n3;
            Cplx w = c_mul(tw_a[i2 * N1 + k1], tw_b[i3 * N1 + k1]);
            if (inv) { w = c_conj(w); }
            dst[base + col * N1 + k1] = c_mul(lds_load(smem_raw, p_cap, c * N1 + k1), w);
        }
    }
}

// 3-Step Pass 2: src[b, N2, N3*N1] -> FFT(N2) * tw_c[i3*N2 + k2] -> dst[b, N3, N2, N1] (100% coalesced!)
template<unsigned int N2, unsigned int TILE_T, unsigned int THRS_PER_FFT, unsigned int BLK_X>
__device__ __forceinline__ void fft_3step_p2_impl(
    const Cplx* src, Cplx* dst, const Cplx* tw_c, ThreeStepP2Params p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int FFTS_PER_PASS = BLK_X / THRS_PER_FFT;
    constexpr unsigned int PASSES = TILE_T / FFTS_PER_PASS;
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n31 = p.n3 * p.n1;
    unsigned int c0 = blockIdx.x * TILE_T;
    unsigned int base = b * (N2 * n31);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;

    #pragma unroll
    for (unsigned int idx = tid; idx < N2 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = c0 + c;
        Cplx val = (col < n31) ? src[base + r * n31 + col] : c_zero();
        lds_store(smem_raw, p_cap, c * N2 + r, val);
    }
    __syncthreads();

    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    bool inv = (p.inverse != 0u);
    #pragma unroll
    for (unsigned int pass = 0u; pass < PASSES; ++pass) {
        unsigned int c = pass * FFTS_PER_PASS + fid;
        stockham_lds_dispatch<N2>(smem_raw, p_cap, c * N2, lt, nullptr, inv);
    }

    #pragma unroll
    for (unsigned int idx = tid; idx < N2 * TILE_T; idx += BLK_X) {
        unsigned int k2 = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = c0 + c;
        if (col < n31) {
            unsigned int i3 = col / p.n1;
            unsigned int k1 = col - i3 * p.n1;
            Cplx w = tw_c[i3 * N2 + k2];
            if (inv) { w = c_conj(w); }
            dst[base + (i3 * N2 + k2) * p.n1 + k1] = c_mul(lds_load(smem_raw, p_cap, c * N2 + k2), w);
        }
    }
}

#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(256) void fft_fs_p1_64(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p)  { fft_fs_pass1_impl<64u, 32u, 8u, 256u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_128(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_pass1_impl<128u, 16u, 8u, 128u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_256(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_pass1_impl<256u, 8u, 16u, 128u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p1_512(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_pass1_impl<512u, 4u, 64u, 256u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p2_32(const Cplx* s, Cplx* d, FourStepPassParams p)  { fft_fs_pass2_impl<32u, 32u, 8u, 256u>(s, d, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p2_64(const Cplx* s, Cplx* d, FourStepPassParams p)  { fft_fs_pass2_impl<64u, 32u, 8u, 256u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_128(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_pass2_impl<128u, 16u, 8u, 128u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_256(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_pass2_impl<256u, 8u, 16u, 128u>(s, d, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p2_512(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_pass2_impl<512u, 4u, 64u, 256u>(s, d, p); }
extern "C" __global__ __launch_bounds__(256) void fft_3step_p1_64(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p)  { fft_3step_p1_impl<64u, 32u, 8u, 256u>(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_128(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p) { fft_3step_p1_impl<128u, 16u, 8u, 128u>(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_256(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p) { fft_3step_p1_impl<256u, 8u, 16u, 128u>(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(256) void fft_3step_p2_64(const Cplx* s, Cplx* d, const Cplx* tc, ThreeStepP2Params p)  { fft_3step_p2_impl<64u, 32u, 8u, 256u>(s, d, tc, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p2_128(const Cplx* s, Cplx* d, const Cplx* tc, ThreeStepP2Params p) { fft_3step_p2_impl<128u, 16u, 8u, 128u>(s, d, tc, p); }
#else
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_64(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p)  { fft_fs_pass1_impl<64u, 16u, 8u, 128u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_128(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_pass1_impl<128u, 8u, 16u, 128u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_256(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_pass1_impl<256u, 4u, 32u, 128u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p1_512(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_pass1_impl<512u, 4u, 64u, 256u>(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_32(const Cplx* s, Cplx* d, FourStepPassParams p)  { fft_fs_pass2_impl<32u, 16u, 8u, 128u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_64(const Cplx* s, Cplx* d, FourStepPassParams p)  { fft_fs_pass2_impl<64u, 16u, 8u, 128u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_128(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_pass2_impl<128u, 8u, 16u, 128u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_256(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_pass2_impl<256u, 4u, 32u, 128u>(s, d, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p2_512(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_pass2_impl<512u, 4u, 64u, 256u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_64(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p)  { fft_3step_p1_impl<64u, 16u, 8u, 128u>(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_128(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p) { fft_3step_p1_impl<128u, 8u, 16u, 128u>(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_256(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p) { fft_3step_p1_impl<256u, 4u, 32u, 128u>(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p2_64(const Cplx* s, Cplx* d, const Cplx* tc, ThreeStepP2Params p)  { fft_3step_p2_impl<64u, 16u, 8u, 128u>(s, d, tc, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p2_128(const Cplx* s, Cplx* d, const Cplx* tc, ThreeStepP2Params p) { fft_3step_p2_impl<128u, 8u, 16u, 128u>(s, d, tc, p); }
#endif

// ---- Single-pass 2D LDS FFT (32x32 all precisions, 64x64 FP32 -> 1 kernel launch, 0 scratch!) ----

extern "C" __global__ __launch_bounds__(256)
void fft_2d_lds_32x32(Cplx* data, Fft2dLdsParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int group = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int p_cap = p.p_cap;
    unsigned int base = bid * 1024u;
    bool inv = (p.inverse != 0u);

    #pragma unroll
    for (unsigned int i = tid; i < 1024u; i += 256u) {
        lds_store(smem_raw, p_cap, i, data[base + i]);
    }
    __syncthreads();

    // 32 row FFTs of length 32
    stockham_lds_32(smem_raw, p_cap, group * 32u, lt, inv);

    // 32 col FFTs of length 32 (4 x 8 strided by 32 in LDS -> pad32 bank-conflict-free!)
    {
        Cplx v[4];
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) {
            v[e] = lds_load(smem_raw, p_cap, (e * 8u + lt) * 32u + group);
        }
        Cplx o[4];
        bfly4(v[0], v[1], v[2], v[3], inv, o);
        __syncthreads();
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) {
            lds_store(smem_raw, p_cap, (e * 8u + lt) * 32u + group, o[e]);
        }
        __syncthreads();
        Cplx u[8];
        if (lt < 4u) {
            u[0] = lds_load(smem_raw, p_cap, (lt * 8u) * 32u + group);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                u[e] = c_mul(lds_load(smem_raw, p_cap, (lt * 8u + e) * 32u + group), tw512((e * lt) << 4, inv));
            }
            bfly8(u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], inv, u);
        }
        __syncthreads();
        if (lt < 4u) {
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) {
                lds_store(smem_raw, p_cap, (e * 4u + lt) * 32u + group, u[e]);
            }
        }
        __syncthreads();
    }

    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int i = tid; i < 1024u; i += 256u) {
        Cplx v = lds_load(smem_raw, p_cap, i);
        data[base + i] = do_scale ? c_scale(v, s) : v;
    }
}

#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(512)
void fft_2d_lds_64x64(Cplx* data, Fft2dLdsParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int group = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int p_cap = p.p_cap;
    unsigned int base = bid * 4096u;
    bool inv = (p.inverse != 0u);

    #pragma unroll
    for (unsigned int i = tid; i < 4096u; i += 512u) {
        lds_store(smem_raw, p_cap, i, data[base + i]);
    }
    __syncthreads();

    // All 64 row FFTs of length 64 in 1 pass (512 threads = 64 x 8)!
    stockham_lds_64(smem_raw, p_cap, group * 64u, lt, inv);

    // All 64 col FFTs of length 64 in 1 pass (512 threads = 64 x 8)!
    {
        unsigned int c = group;
        Cplx v[8];
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            v[e] = lds_load(smem_raw, p_cap, (e * 8u + lt) * 64u + c);
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        __syncthreads();
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            lds_store(smem_raw, p_cap, (e * 8u + lt) * 64u + c, v[e]);
        }
        __syncthreads();
        v[0] = lds_load(smem_raw, p_cap, (lt * 8u) * 64u + c);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load(smem_raw, p_cap, (lt * 8u + e) * 64u + c), tw512((e * lt) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        __syncthreads();
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            lds_store(smem_raw, p_cap, (e * 8u + lt) * 64u + c, v[e]);
        }
        __syncthreads();
    }

    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int i = tid; i < 4096u; i += 512u) {
        Cplx v = lds_load(smem_raw, p_cap, i);
        data[base + i] = do_scale ? c_scale(v, s) : v;
    }
}
#endif

// ---- Single-pass 32-bank conflict-free SoA LDS mixed-radix (radix-8/4/2/3/5/7) batched 1D FFT ----
extern "C" __global__ void fft_lds_mixed(
    Cplx* data,
    const Cplx* twiddles,
    LdsMixedParams p)
{
    extern __shared__ unsigned char smem_raw[];

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    unsigned int n = p.n;
    unsigned int p_cap = (pad32(2u * n) + 15u) & ~15u;
    unsigned int base = bid * n;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < n; i += tgs) {
        lds_store(smem_raw, p_cap, i, data[base + i]);
    }
    __syncthreads();

    unsigned int src_off = 0u;
    unsigned int dst_off = n;

    for (unsigned int st = 0u; st < p.num_stages; ++st) {
        unsigned int r = p.radices[st];
        unsigned int m = p.ms[st];
        unsigned int q = p.qs[st];
        unsigned int tw_off = p.tw_offsets[st];
        unsigned int mq = m * q;
        unsigned int bf = n / r;

        for (unsigned int idx = tid; idx < bf; idx += tgs) {
            unsigned int j = idx / q;
            unsigned int lane = idx - j * q;
            unsigned int sbase = src_off + j * (r * q) + lane;
            unsigned int dbase = dst_off + j * q + lane;

            if (r == 8u) {
                unsigned int tw_i = tw_off + 7u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                Cplx w5 = twiddles[tw_i + 4u];
                Cplx w6 = twiddles[tw_i + 5u];
                Cplx w7 = twiddles[tw_i + 6u];
                if (inv) {
                    w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4);
                    w5 = c_conj(w5); w6 = c_conj(w6); w7 = c_conj(w7);
                }
                Cplx out[8];
                bfly8(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 4u * q), w4),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 5u * q), w5),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 6u * q), w6),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 7u * q), w7),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
                lds_store(smem_raw, p_cap, dbase + 4u * mq, out[4]);
                lds_store(smem_raw, p_cap, dbase + 5u * mq, out[5]);
                lds_store(smem_raw, p_cap, dbase + 6u * mq, out[6]);
                lds_store(smem_raw, p_cap, dbase + 7u * mq, out[7]);
            } else if (r == 4u) {
                unsigned int tw_i = tw_off + 3u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); }
                Cplx out[4];
                bfly4(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
            } else if (r == 2u) {
                Cplx w1 = twiddles[tw_off + j];
                if (inv) { w1 = c_conj(w1); }
                Cplx out[2];
                bfly2(lds_load(smem_raw, p_cap, sbase), c_mul(lds_load(smem_raw, p_cap, sbase + q), w1), out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
            } else if (r == 3u) {
                unsigned int tw_i = tw_off + 2u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); }
                Cplx out[3];
                bfly3(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
            } else if (r == 5u) {
                unsigned int tw_i = tw_off + 4u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4); }
                Cplx out[5];
                bfly5(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 4u * q), w4),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
                lds_store(smem_raw, p_cap, dbase + 4u * mq, out[4]);
            } else {
                unsigned int tw_i = tw_off + 6u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                Cplx w5 = twiddles[tw_i + 4u];
                Cplx w6 = twiddles[tw_i + 5u];
                if (inv) {
                    w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3);
                    w4 = c_conj(w4); w5 = c_conj(w5); w6 = c_conj(w6);
                }
                Cplx out[7];
                bfly7(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 4u * q), w4),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 5u * q), w5),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 6u * q), w6),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
                lds_store(smem_raw, p_cap, dbase + 4u * mq, out[4]);
                lds_store(smem_raw, p_cap, dbase + 5u * mq, out[5]);
                lds_store(smem_raw, p_cap, dbase + 6u * mq, out[6]);
            }
        }

        __syncthreads();
        unsigned int tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    for (unsigned int i = tid; i < n; i += tgs) {
        data[base + i] = c_scale(lds_load(smem_raw, p_cap, src_off + i), s);
    }
}

// ---- Global Stockham kernels (radices 2, 3, 4, 5, 7, 8) ----

extern "C" __global__ void stockham_r2(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int half_n = p.n >> 1;
    if (gid >= p.batch * half_n) { return; }
    unsigned int b = gid / half_n;
    unsigned int idx = gid - b * half_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (2u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    Cplx w1 = twiddles[p.tw_offset + j];
    if (p.inverse != 0u) { w1 = c_conj(w1); }
    Cplx out[2];
    bfly2(src[sbase], c_mul(src[sbase + p.q], w1), out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
}

extern "C" __global__ void stockham_r3(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int third_n = p.n / 3u;
    if (gid >= p.batch * third_n) { return; }
    unsigned int b = gid / third_n;
    unsigned int idx = gid - b * third_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (3u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 2u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); }
    Cplx out[3];
    bfly3(src[sbase], c_mul(src[sbase + p.q], w1), c_mul(src[sbase + 2u * p.q], w2), inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
}

extern "C" __global__ void stockham_r4(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int q_n = p.n >> 2;
    if (gid >= p.batch * q_n) { return; }
    unsigned int b = gid / q_n;
    unsigned int idx = gid - b * q_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (4u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 3u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); }
    Cplx out[4];
    bfly4(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
}

extern "C" __global__ void stockham_r5(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int fifth_n = p.n / 5u;
    if (gid >= p.batch * fifth_n) { return; }
    unsigned int b = gid / fifth_n;
    unsigned int idx = gid - b * fifth_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (5u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 4u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    Cplx w4 = twiddles[tw_i + 3u];
    if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4); }
    Cplx out[5];
    bfly5(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
}

extern "C" __global__ void stockham_r7(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int seventh_n = p.n / 7u;
    if (gid >= p.batch * seventh_n) { return; }
    unsigned int b = gid / seventh_n;
    unsigned int idx = gid - b * seventh_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (7u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 6u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    Cplx w4 = twiddles[tw_i + 3u];
    Cplx w5 = twiddles[tw_i + 4u];
    Cplx w6 = twiddles[tw_i + 5u];
    if (inv) {
        w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3);
        w4 = c_conj(w4); w5 = c_conj(w5); w6 = c_conj(w6);
    }
    Cplx out[7];
    bfly7(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        c_mul(src[sbase + 5u * p.q], w5),
        c_mul(src[sbase + 6u * p.q], w6),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
    dst[dbase + 5u * mq] = out[5];
    dst[dbase + 6u * mq] = out[6];
}

extern "C" __global__ void stockham_r8(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int eighth_n = p.n >> 3;
    if (gid >= p.batch * eighth_n) { return; }
    unsigned int b = gid / eighth_n;
    unsigned int idx = gid - b * eighth_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (8u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 7u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    Cplx w4 = twiddles[tw_i + 3u];
    Cplx w5 = twiddles[tw_i + 4u];
    Cplx w6 = twiddles[tw_i + 5u];
    Cplx w7 = twiddles[tw_i + 6u];
    if (inv) {
        w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4);
        w5 = c_conj(w5); w6 = c_conj(w6); w7 = c_conj(w7);
    }
    Cplx out[8];
    bfly8(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        c_mul(src[sbase + 5u * p.q], w5),
        c_mul(src[sbase + 6u * p.q], w6),
        c_mul(src[sbase + 7u * p.q], w7),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
    dst[dbase + 5u * mq] = out[5];
    dst[dbase + 6u * mq] = out[6];
    dst[dbase + 7u * mq] = out[7];
}

// ---- Scale/Copy, Zero, Four-Step Twiddle, 32x32 Bank-Conflict-Free SoA LDS Transpose ----

extern "C" __global__ void zero_u32(unsigned int* dst, ZeroU32Params p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < p.count_u32) {
        dst[gid] = 0u;
    }
}

extern "C" __global__ void scale_copy(const Cplx* src, Cplx* dst, ScaleCopyParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) { return; }
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = c_scale(src[gid], s);
}

extern "C" __global__ void four_step_twiddle(Cplx* data, const Cplx* twiddles, FourStepTwiddleParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.total) { return; }
    unsigned int k = gid % p.mat_len;
    Cplx w = twiddles[k];
    if (p.inverse != 0u) { w = c_conj(w); }
    data[gid] = c_mul(data[gid], w);
}

// 32x32 SoA bank-conflict-free tiled transpose (blockDim = (32, 8, 1), 4 elems/thread).
extern "C" __global__ void transpose_2d(const Cplx* src, Cplx* dst, TransposeParams p) {
#ifdef FURRIER_IS_F32
    __shared__ float t_re[32][33];
    __shared__ float t_im[32][33];
#elif defined(FURRIER_IS_DS)
    __shared__ float t_r0[32][33];
    __shared__ float t_r1[32][33];
    __shared__ float t_i0[32][33];
    __shared__ float t_i1[32][33];
#else
    __shared__ double t_re[32][33];
    __shared__ double t_im[32][33];
#endif
    unsigned int b = blockIdx.z;
    if (b >= p.batch) { return; }
    unsigned int mat_off = b * p.rows * p.cols;
    unsigned int x = blockIdx.x * 32u + threadIdx.x;
    unsigned int y0 = blockIdx.y * 32u + threadIdx.y;

    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int y = y0 + j;
        if (y < p.rows && x < p.cols) {
            Cplx v = src[mat_off + y * p.cols + x];
#ifdef FURRIER_IS_F32
            t_re[threadIdx.y + j][threadIdx.x] = v.x;
            t_im[threadIdx.y + j][threadIdx.x] = v.y;
#elif defined(FURRIER_IS_DS)
            t_r0[threadIdx.y + j][threadIdx.x] = v.x;
            t_r1[threadIdx.y + j][threadIdx.x] = v.y;
            t_i0[threadIdx.y + j][threadIdx.x] = v.z;
            t_i1[threadIdx.y + j][threadIdx.x] = v.w;
#else
            t_re[threadIdx.y + j][threadIdx.x] = v.x;
            t_im[threadIdx.y + j][threadIdx.x] = v.y;
#endif
        }
    }
    __syncthreads();

    unsigned int ox = blockIdx.y * 32u + threadIdx.x;
    unsigned int oy0 = blockIdx.x * 32u + threadIdx.y;
    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int oy = oy0 + j;
        if (oy < p.cols && ox < p.rows) {
#ifdef FURRIER_IS_F32
            Cplx v = make_float2(t_re[threadIdx.x][threadIdx.y + j], t_im[threadIdx.x][threadIdx.y + j]);
#elif defined(FURRIER_IS_DS)
            Cplx v = make_float4(
                t_r0[threadIdx.x][threadIdx.y + j], t_r1[threadIdx.x][threadIdx.y + j],
                t_i0[threadIdx.x][threadIdx.y + j], t_i1[threadIdx.x][threadIdx.y + j]);
#else
            Cplx v = make_double2(t_re[threadIdx.x][threadIdx.y + j], t_im[threadIdx.x][threadIdx.y + j]);
#endif
            dst[mat_off + oy * p.rows + ox] = v;
        }
    }
}

// ---- Bluestein arbitrary-size convolution kernels ----

extern "C" __global__ void bluestein_prep(
    const Cplx* src, Cplx* padded, const Cplx* chirp, BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.m) { return; }
    unsigned int b = gid / p.m;
    unsigned int i = gid - b * p.m;
    if (i < p.n) {
        Cplx x = src[b * p.n + i];
        if (p.inverse != 0u) { x = c_conj(x); }
        padded[gid] = c_mul(x, chirp[i]);
    } else {
        padded[gid] = c_zero();
    }
}

extern "C" __global__ void bluestein_mul(
    Cplx* padded, const Cplx* kernel_fft, BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.m) { return; }
    unsigned int i = gid % p.m;
    padded[gid] = c_mul(padded[gid], kernel_fft[i]);
}

extern "C" __global__ void bluestein_finish(
    const Cplx* padded, Cplx* dst, const Cplx* chirp, BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    Cplx y = c_mul(padded[b * p.m + i], chirp[i]);
    if (p.inverse != 0u) { y = c_conj(y); }
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = c_scale(y, s);
}

// ---- RFFT / IRFFT unpack/pack helpers (for large or odd lengths) ----

extern "C" __global__ void rfft_unpack_even(
    const Cplx* z, Cplx* spec, const Cplx* half_twiddles, RfftParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int zbase = b * p.half_n;

    if (k == 0u) {
        Cplx z0 = z[zbase];
        spec[gid] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
        return;
    }
    if (k == p.half_n) {
        Cplx z0 = z[zbase];
        spec[gid] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
        return;
    }

    Cplx a = z[zbase + k];
    Cplx bval = c_conj(z[zbase + (p.half_n - k)]);
    RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
    Cplx even_part = c_scale(c_add(a, bval), half_v);
    RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
    RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
    Cplx odd_part = c_make(odd_re, odd_im);
    spec[gid] = c_add(even_part, c_mul(odd_part, half_twiddles[k]));
}

extern "C" __global__ void irfft_pack_even(
    const Cplx* spec, Cplx* z, const Cplx* half_twiddles, RfftParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.half_n) { return; }
    unsigned int b = gid / p.half_n;
    unsigned int k = gid - b * p.half_n;
    unsigned int sbase = b * p.spec_len;

    if (k == 0u) {
        RealT dc = c_re(spec[sbase]);
        RealT nyq = c_re(spec[sbase + p.half_n]);
        z[gid] = c_make(r_add(dc, nyq), r_sub(dc, nyq));
        return;
    }

    Cplx a = spec[sbase + k];
    Cplx bval = c_conj(spec[sbase + (p.half_n - k)]);
    Cplx sum = c_add(a, bval);
    Cplx diff = c_sub(a, bval);
    Cplx rot = c_mul(diff, c_conj(half_twiddles[k]));
    z[gid] = c_make(r_sub(c_re(sum), c_im(rot)), r_add(c_im(sum), c_re(rot)));
}

extern "C" __global__ void real_to_complex(const RealT* src, Cplx* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    dst[gid] = c_make(src[gid], r_zero());
}

extern "C" __global__ void slice_spectrum(const Cplx* src, Cplx* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    dst[gid] = src[b * p.n + k];
}

extern "C" __global__ void expand_hermitian(const Cplx* spec, Cplx* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    unsigned int sbase = b * p.spec_len;
    if (k == 0u) {
        dst[gid] = c_make(c_re(spec[sbase]), r_zero());
    } else if (k < p.spec_len) {
        dst[gid] = spec[sbase + k];
    } else {
        dst[gid] = c_conj(spec[sbase + (p.n - k)]);
    }
}

extern "C" __global__ void complex_to_real(const Cplx* src, RealT* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = r_mul(c_re(src[gid]), s);
}

// ---- Convolution, STFT/ISTFT Overlap-Add, Welch, Torus Scatter/Gather ----

extern "C" __global__ void convolve_pointwise_mul(
    Cplx* data, const Cplx* kernel_spec, PointwiseMulParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int k = gid % p.spec_len;
    data[gid] = c_mul(data[gid], kernel_spec[k]);
}

extern "C" __global__ void convolve_pad_blocks(
    const RealT* signal, RealT* blocks_out, ConvolveBlocksParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.num_blocks * p.fft_len) { return; }
    unsigned int b = gid / p.fft_len;
    unsigned int i = gid - b * p.fft_len;
    if (i < p.block_len) {
        unsigned int sig_idx = b * p.block_len + i;
        blocks_out[gid] = (sig_idx < p.sig_len) ? signal[sig_idx] : r_zero();
    } else {
        blocks_out[gid] = r_zero();
    }
}

extern "C" __global__ void convolve_overlap_add(
    const RealT* blocks_in, RealT* out_sig, ConvolveBlocksParams p)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.full_len) { return; }
    unsigned int b_end = i / p.block_len;
    if (b_end >= p.num_blocks) { b_end = p.num_blocks - 1u; }
    unsigned int b_start = (i + 1u > p.fft_len) ? ((i + 1u - p.fft_len + p.block_len - 1u) / p.block_len) : 0u;
    RealT acc = r_zero();
    for (unsigned int b = b_start; b <= b_end; ++b) {
        unsigned int off = i - b * p.block_len;
        if (off < p.fft_len) {
            acc = r_add(acc, blocks_in[b * p.fft_len + off]);
        }
    }
    out_sig[i] = acc;
}

extern "C" __global__ void stft_istft_overlap_add(
    const RealT* frames_time, const RealT* window, RealT* out_sig, IstftOverlapParams p)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.target_len) { return; }
    unsigned int pos = i + p.pad_left;
    unsigned int f_end = pos / p.hop_len;
    if (f_end >= p.num_frames) { f_end = p.num_frames - 1u; }
    unsigned int f_start = (pos + 1u > p.win_len) ? ((pos + 1u - p.win_len + p.hop_len - 1u) / p.hop_len) : 0u;
    double acc = 0.0;
    double norm = 0.0;
    for (unsigned int f = f_start; f <= f_end; ++f) {
        unsigned int off = pos - f * p.hop_len;
        if (off < p.win_len) {
            double wi = r_to_f64(window[off]);
            double xi = r_to_f64(frames_time[f * p.nfft + off]);
            acc += xi * wi;
            norm += wi * wi;
        }
    }
    out_sig[i] = (norm > 1e-18) ? r_from_f64(acc / norm) : r_zero();
}

extern "C" __global__ void psd_accum_real(
    const Cplx* spec, double* psd_out, PsdAccumParams p)
{
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.spec_len) { return; }
    double sum = 0.0;
    for (unsigned int s = 0u; s < p.num_segments; ++s) {
        sum += c_norm2_f64(spec[s * p.spec_len + k]);
    }
    double val = sum * p.scale_f64;
    if (p.one_sided != 0u) {
        bool is_dc = (k == 0u);
        bool is_nyq = ((p.nfft & 1u) == 0u) && (k == p.spec_len - 1u);
        if (!is_dc && !is_nyq) {
            val *= 2.0;
        }
    }
    psd_out[k] = val;
}

extern "C" __global__ void window_frame_real(
    const RealT* signal, const RealT* window, RealT* frames_out, WindowFrameParams p)
{
    unsigned int f = blockIdx.x;
    if (f >= p.num_frames) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    long long base_i = (long long)(f * p.hop_len) - (long long)p.pad_left;

    __shared__ double s_sum_y[256];
    __shared__ double s_sum_iy[256];
    __shared__ double s_mean;
    __shared__ double s_slope;

    if (p.detrend_mode != 0u) {
        // Parallel workgroup reduction across up to 256 threads (zero serial tid==0 stall).
        unsigned int active = (tgs < 256u) ? tgs : 256u;
        if (tid < active) {
            double acc_y = 0.0;
            double acc_iy = 0.0;
            for (unsigned int i = tid; i < p.seg_len; i += active) {
                long long idx = base_i + (long long)i;
                double v = (idx >= 0 && (unsigned long long)idx < (unsigned long long)p.sig_len)
                    ? r_to_f64(signal[(unsigned int)idx])
                    : 0.0;
                acc_y += v;
                acc_iy += (double)i * v;
            }
            s_sum_y[tid] = acc_y;
            s_sum_iy[tid] = acc_iy;
        }
        __syncthreads();

        for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride && (tid + stride) < active) {
                s_sum_y[tid] += s_sum_y[tid + stride];
                s_sum_iy[tid] += s_sum_iy[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0u) {
            double n_d = (double)p.seg_len;
            double mean = s_sum_y[0] / n_d;
            s_mean = mean;
            if (p.detrend_mode == 2u && p.seg_len > 1u) {
                double xm = 0.5 * (n_d - 1.0);
                double var = n_d * (n_d * n_d - 1.0) / 12.0;
                s_slope = (s_sum_iy[0] - n_d * xm * mean) / var;
            } else {
                s_slope = 0.0;
            }
        }
        __syncthreads();
    }

    double mean = (p.detrend_mode != 0u) ? s_mean : 0.0;
    double slope = (p.detrend_mode == 2u) ? s_slope : 0.0;
    double xm = 0.5 * ((double)p.seg_len - 1.0);
    unsigned int out_base = f * p.nfft;

    for (unsigned int i = tid; i < p.nfft; i += tgs) {
        if (i < p.seg_len) {
            long long idx = base_i + (long long)i;
            RealT sample = (idx >= 0 && (unsigned long long)idx < (unsigned long long)p.sig_len)
                ? signal[(unsigned int)idx]
                : r_zero();
            if (p.detrend_mode != 0u) {
                double trend = mean + slope * ((double)i - xm);
                sample = r_sub(sample, r_from_f64(trend));
            }
            frames_out[out_base + i] = r_mul(sample, window[i]);
        } else {
            frames_out[out_base + i] = r_zero();
        }
    }
}

extern "C" __global__ void torus_scatter_tones(
    const Cplx* spec_batch,
    const TorusToneMapEntry* map,
    Cplx* half_batch,
    TorusMapParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_tones) { return; }
    unsigned int b = gid / p.num_tones;
    unsigned int t = gid - b * p.num_tones;
    unsigned int hbase = b * p.spec_buf_len;
    Cplx v = spec_batch[gid];
    TorusToneMapEntry m = map[t];
    if (m.kind == 0u) {
        half_batch[hbase] = c_make(c_re(v), r_zero());
    } else if (m.kind == 1u) {
        half_batch[hbase + m.pos_idx] = v;
    } else if (m.kind == 2u) {
        half_batch[hbase + m.conj_idx] = c_conj(v);
    } else {
        half_batch[hbase + m.pos_idx] = v;
        half_batch[hbase + m.conj_idx] = c_conj(v);
    }
}

extern "C" __global__ void torus_gather_tones(
    const Cplx* half_batch,
    const TorusToneMapEntry* map,
    Cplx* spec_out,
    TorusMapParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_tones) { return; }
    unsigned int b = gid / p.num_tones;
    unsigned int t = gid - b * p.num_tones;
    unsigned int hbase = b * p.spec_buf_len;
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    TorusToneMapEntry m = map[t];
    if (m.kind == 0u) {
        Cplx z = half_batch[hbase];
        spec_out[gid] = c_make(r_mul(c_re(z), s), r_zero());
    } else if (m.kind == 2u) {
        Cplx z = half_batch[hbase + m.conj_idx];
        spec_out[gid] = c_conj(c_scale(z, s));
    } else {
        Cplx z = half_batch[hbase + m.pos_idx];
        spec_out[gid] = c_scale(z, s);
    }
}

// ---- NUFFT Type-1 GPU Spreading + Type-2 Interpolation + Deconvolution (1D/2D/3D) ----

__device__ __forceinline__ void atomicAdd_f64(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        double sum = __longlong_as_double((long long)assumed) + val;
        old = atomicCAS(addr_ull, assumed, (unsigned long long)__double_as_longlong(sum));
    } while (assumed != old);
}

extern "C" __global__ void nufft_double2_to_ds(
    unsigned char* grid_raw, NufftDeconvParams p)
{
#ifdef FURRIER_IS_DS
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_grid) { return; }
    const double2* src = reinterpret_cast<const double2*>(grid_raw);
    float4* dst = reinterpret_cast<float4*>(grid_raw);
    double2 v = src[idx];
    float2 re = r_from_f64(v.x);
    float2 im = r_from_f64(v.y);
    dst[idx] = make_float4(re.x, re.y, im.x, im.y);
#else
    (void)grid_raw;
    (void)p;
#endif
}

extern "C" __global__ void nufft_spread_1d(
    const double* x_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftInterp1dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u = x_coords[j] * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;
    Cplx cj = c_vals[j];

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float uf = (float)u;
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        float z = ((float)gi - uf) * inv_hw;
        float arg = 1.0f - z * z;
        if (arg > 0.0f) {
            float w = expf(beta_f * (sqrtf(arg) - 1.0f));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            atomicAdd(&grid_f[2u * (unsigned int)wrapped], cj.x * w);
            atomicAdd(&grid_f[2u * (unsigned int)wrapped + 1u], cj.y * w);
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double cr = r_to_f64(c_re(cj));
    double ci = r_to_f64(c_im(cj));
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        if (arg > 0.0) {
            double w = exp(p.beta * (sqrt(arg) - 1.0));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            atomicAdd_f64(&grid_d[2u * (unsigned int)wrapped], cr * w);
            atomicAdd_f64(&grid_d[2u * (unsigned int)wrapped + 1u], ci * w);
        }
    }
#endif
}

extern "C" __global__ void nufft_spread_2d(
    const double* x1_coords,
    const double* x2_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftInterp2dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    Cplx cj = c_vals[j];

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1;
    float u2f = (float)u2;
    float w1_arr[24], w2_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int row = idx1_arr[t1] * p.g2;
        float cr1 = cj.x * w1;
        float ci1 = cj.y * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            unsigned int cell = row + idx2_arr[t2];
            atomicAdd(&grid_f[2u * cell], cr1 * w2);
            atomicAdd(&grid_f[2u * cell + 1u], ci1 * w2);
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);
    }
    double cr = r_to_f64(c_re(cj));
    double ci = r_to_f64(c_im(cj));
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int row = idx1_arr[t1] * p.g2;
        double cr1 = cr * w1;
        double ci1 = ci * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int cell = row + idx2_arr[t2];
            atomicAdd_f64(&grid_d[2u * cell], cr1 * w2);
            atomicAdd_f64(&grid_d[2u * cell + 1u], ci1 * w2);
        }
    }
#endif
}

extern "C" __global__ void nufft_spread_3d(
    const double* x1_coords,
    const double* x2_coords,
    const double* x3_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftInterp3dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    double u3 = x3_coords[j] * ((double)p.g3 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    u3 = u3 - floor(u3 / (double)p.g3) * (double)p.g3;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    int i3_0 = (int)floor(u3) - half_w + 1;
    Cplx cj = c_vals[j];

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1, u2f = (float)u2, u3f = (float)u3;
    float w1_arr[24], w2_arr[24], w3_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);

        int g3i = i3_0 + (int)t;
        float z3 = ((float)g3i - u3f) * inv_hw;
        float a3 = 1.0f - z3 * z3;
        w3_arr[t] = (a3 > 0.0f) ? expf(beta_f * (sqrtf(a3) - 1.0f)) : 0.0f;
        int m3 = g3i % (int)p.g3;
        idx3_arr[t] = (unsigned int)((m3 < 0) ? (m3 + (int)p.g3) : m3);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int plane = idx1_arr[t1] * p.g2;
        float cr1 = cj.x * w1, ci1 = cj.y * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            unsigned int row = (plane + idx2_arr[t2]) * p.g3;
            float cr12 = cr1 * w2, ci12 = ci1 * w2;
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                float w3 = w3_arr[t3];
                if (w3 == 0.0f) { continue; }
                unsigned int cell = row + idx3_arr[t3];
                atomicAdd(&grid_f[2u * cell], cr12 * w3);
                atomicAdd(&grid_f[2u * cell + 1u], ci12 * w3);
            }
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24], w3_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);

        int g3i = i3_0 + (int)t;
        double z3 = ((double)g3i - u3) * inv_hw;
        double a3 = 1.0 - z3 * z3;
        w3_arr[t] = (a3 > 0.0) ? exp(p.beta * (sqrt(a3) - 1.0)) : 0.0;
        int m3 = g3i % (int)p.g3;
        idx3_arr[t] = (unsigned int)((m3 < 0) ? (m3 + (int)p.g3) : m3);
    }
    double cr = r_to_f64(c_re(cj));
    double ci = r_to_f64(c_im(cj));
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int plane = idx1_arr[t1] * p.g2;
        double cr1 = cr * w1, ci1 = ci * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int row = (plane + idx2_arr[t2]) * p.g3;
            double cr12 = cr1 * w2, ci12 = ci1 * w2;
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                double w3 = w3_arr[t3];
                if (w3 == 0.0) { continue; }
                unsigned int cell = row + idx3_arr[t3];
                atomicAdd_f64(&grid_d[2u * cell], cr12 * w3);
                atomicAdd_f64(&grid_d[2u * cell + 1u], ci12 * w3);
            }
        }
    }
#endif
}

extern "C" __global__ void nufft_deconvolve_1d(
    const Cplx* grid_fft, const RealT* inv_phi, Cplx* modes_out, NufftDeconvParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_modes) { return; }
    int half_m = (int)(p.n_modes / 2u);
    int k = (int)idx - half_m;
    unsigned int g_idx = (k >= 0) ? (unsigned int)k : (unsigned int)((int)p.n_grid + k);
    modes_out[idx] = c_scale(grid_fft[g_idx], inv_phi[idx]);
}

extern "C" __global__ void nufft_pad_deconvolve_1d(
    const Cplx* modes_in, const RealT* inv_phi, Cplx* grid_out, NufftDeconvParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_modes) { return; }
    int half_m = (int)(p.n_modes / 2u);
    int k = (int)idx - half_m;
    unsigned int g_idx = (k >= 0) ? (unsigned int)k : (unsigned int)((int)p.n_grid + k);
    grid_out[g_idx] = c_scale(modes_in[idx], inv_phi[idx]);
}

extern "C" __global__ void nufft_interp_1d(
    const Cplx* grid, const double* x_coords, Cplx* out, NufftInterp1dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double x = x_coords[j];
    double u = x * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;
    Cplx acc = c_zero();
#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float uf = (float)u;
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        float z = ((float)gi - uf) * inv_hw;
        float arg = 1.0f - z * z;
        if (arg > 0.0f) {
            float w = expf(beta_f * (sqrtf(arg) - 1.0f));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            acc = c_add(acc, c_scale(grid[(unsigned int)wrapped], w));
        }
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        if (arg > 0.0) {
            double w = exp(p.beta * (sqrt(arg) - 1.0));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            Cplx g = grid[(unsigned int)wrapped];
            acc_re = fma(r_to_f64(c_re(g)), w, acc_re);
            acc_im = fma(r_to_f64(c_im(g)), w, acc_im);
        }
    }
    acc = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
#endif
    out[j] = acc;
}

extern "C" __global__ void nufft_deconvolve_2d(
    const Cplx* grid_fft,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    Cplx* modes_out,
    NufftDeconv2dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.m1 * p.m2) { return; }
    unsigned int i1 = idx / p.m2;
    unsigned int i2 = idx - i1 * p.m2;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    RealT s = r_mul(inv_phi1[i1], inv_phi2[i2]);
    modes_out[idx] = c_scale(grid_fft[gi1 * p.g2 + gi2], s);
}

extern "C" __global__ void nufft_pad_deconvolve_2d(
    const Cplx* modes_in,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    Cplx* grid_out,
    NufftDeconv2dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.m1 * p.m2) { return; }
    unsigned int i1 = idx / p.m2;
    unsigned int i2 = idx - i1 * p.m2;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    RealT s = r_mul(inv_phi1[i1], inv_phi2[i2]);
    grid_out[gi1 * p.g2 + gi2] = c_scale(modes_in[idx], s);
}

extern "C" __global__ void nufft_interp_2d(
    const Cplx* grid,
    const double* x1_coords,
    const double* x2_coords,
    Cplx* out,
    NufftInterp2dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    Cplx acc = c_zero();

#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1, u2f = (float)u2;
    float w1_arr[24], w2_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((w1m < 0) ? (w1m + (int)p.g1) : w1m);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((w2m < 0) ? (w2m + (int)p.g2) : w2m);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int row_off = idx1_arr[t1] * p.g2;
        Cplx row_acc = c_zero();
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            row_acc = c_add(row_acc, c_scale(grid[row_off + idx2_arr[t2]], w2));
        }
        acc = c_add(acc, c_scale(row_acc, w1));
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24];
    int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (w1m < 0) ? (w1m + (int)p.g1) : w1m;

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (w2m < 0) ? (w2m + (int)p.g2) : w2m;
    }
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int row_off = (unsigned int)idx1_arr[t1] * p.g2;
        double row_re = 0.0;
        double row_im = 0.0;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            Cplx g = grid[row_off + (unsigned int)idx2_arr[t2]];
            row_re = fma(r_to_f64(c_re(g)), w2, row_re);
            row_im = fma(r_to_f64(c_im(g)), w2, row_im);
        }
        acc_re = fma(row_re, w1, acc_re);
        acc_im = fma(row_im, w1, acc_im);
    }
    acc = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
#endif
    out[j] = acc;
}

extern "C" __global__ void nufft_deconvolve_3d(
    const Cplx* grid_fft,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    const RealT* inv_phi3,
    Cplx* modes_out,
    NufftDeconv3dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m23 = p.m2 * p.m3;
    if (idx >= p.m1 * m23) { return; }
    unsigned int i1 = idx / m23;
    unsigned int rem = idx - i1 * m23;
    unsigned int i2 = rem / p.m3;
    unsigned int i3 = rem - i2 * p.m3;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    int k3 = (int)i3 - (int)(p.m3 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    unsigned int gi3 = (k3 >= 0) ? (unsigned int)k3 : (unsigned int)((int)p.g3 + k3);
    RealT s = r_mul(r_mul(inv_phi1[i1], inv_phi2[i2]), inv_phi3[i3]);
    modes_out[idx] = c_scale(grid_fft[(gi1 * p.g2 + gi2) * p.g3 + gi3], s);
}

extern "C" __global__ void nufft_pad_deconvolve_3d(
    const Cplx* modes_in,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    const RealT* inv_phi3,
    Cplx* grid_out,
    NufftDeconv3dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m23 = p.m2 * p.m3;
    if (idx >= p.m1 * m23) { return; }
    unsigned int i1 = idx / m23;
    unsigned int rem = idx - i1 * m23;
    unsigned int i2 = rem / p.m3;
    unsigned int i3 = rem - i2 * p.m3;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    int k3 = (int)i3 - (int)(p.m3 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    unsigned int gi3 = (k3 >= 0) ? (unsigned int)k3 : (unsigned int)((int)p.g3 + k3);
    RealT s = r_mul(r_mul(inv_phi1[i1], inv_phi2[i2]), inv_phi3[i3]);
    grid_out[(gi1 * p.g2 + gi2) * p.g3 + gi3] = c_scale(modes_in[idx], s);
}

extern "C" __global__ void nufft_interp_3d(
    const Cplx* grid,
    const double* x1_coords,
    const double* x2_coords,
    const double* x3_coords,
    Cplx* out,
    NufftInterp3dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    double u3 = x3_coords[j] * ((double)p.g3 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    u3 = u3 - floor(u3 / (double)p.g3) * (double)p.g3;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    int i3_0 = (int)floor(u3) - half_w + 1;
    Cplx acc = c_zero();

#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1, u2f = (float)u2, u3f = (float)u3;
    float w1_arr[24], w2_arr[24], w3_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((w1m < 0) ? (w1m + (int)p.g1) : w1m);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((w2m < 0) ? (w2m + (int)p.g2) : w2m);

        int g3i = i3_0 + (int)t;
        float z3 = ((float)g3i - u3f) * inv_hw;
        float a3 = 1.0f - z3 * z3;
        w3_arr[t] = (a3 > 0.0f) ? expf(beta_f * (sqrtf(a3) - 1.0f)) : 0.0f;
        int w3m = g3i % (int)p.g3;
        idx3_arr[t] = (unsigned int)((w3m < 0) ? (w3m + (int)p.g3) : w3m);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int plane_off = idx1_arr[t1] * p.g2;
        Cplx plane_acc = c_zero();
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            unsigned int row_off = (plane_off + idx2_arr[t2]) * p.g3;
            Cplx row_acc = c_zero();
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                float w3 = w3_arr[t3];
                if (w3 == 0.0f) { continue; }
                row_acc = c_add(row_acc, c_scale(grid[row_off + idx3_arr[t3]], w3));
            }
            plane_acc = c_add(plane_acc, c_scale(row_acc, w2));
        }
        acc = c_add(acc, c_scale(plane_acc, w1));
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24], w3_arr[24];
    int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (w1m < 0) ? (w1m + (int)p.g1) : w1m;

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (w2m < 0) ? (w2m + (int)p.g2) : w2m;

        int g3i = i3_0 + (int)t;
        double z3 = ((double)g3i - u3) * inv_hw;
        double a3 = 1.0 - z3 * z3;
        w3_arr[t] = (a3 > 0.0) ? exp(p.beta * (sqrt(a3) - 1.0)) : 0.0;
        int w3m = g3i % (int)p.g3;
        idx3_arr[t] = (w3m < 0) ? (w3m + (int)p.g3) : w3m;
    }
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int plane_off = (unsigned int)idx1_arr[t1] * p.g2;
        double plane_re = 0.0;
        double plane_im = 0.0;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int row_off = (plane_off + (unsigned int)idx2_arr[t2]) * p.g3;
            double row_re = 0.0;
            double row_im = 0.0;
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                double w3 = w3_arr[t3];
                if (w3 == 0.0) { continue; }
                Cplx g = grid[row_off + (unsigned int)idx3_arr[t3]];
                row_re = fma(r_to_f64(c_re(g)), w3, row_re);
                row_im = fma(r_to_f64(c_im(g)), w3, row_im);
            }
            plane_re = fma(row_re, w2, plane_re);
            plane_im = fma(row_im, w2, plane_im);
        }
        acc_re = fma(plane_re, w1, acc_re);
        acc_im = fma(plane_im, w1, acc_im);
    }
    acc = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
#endif
    out[j] = acc;
}

// ---- Coalesced APFT Batch Kernels (synth stored as num_dof x num_samples; analysis as num_samples x num_dof) ----

extern "C" __global__ void apft_inverse_batch(
    const RealT* synth_col_major,
    const Cplx* spec_in,
    RealT* time_out,
    ApftBatchParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_samples) { return; }
    unsigned int b = gid / p.num_samples;
    unsigned int n = gid - b * p.num_samples;
    unsigned int spec_off = b * p.num_tones;

    RealT acc = r_mul(synth_col_major[n], c_re(spec_in[spec_off]));
    for (unsigned int k = 1u; k < p.num_tones; ++k) {
        Cplx ck = spec_in[spec_off + k];
        acc = r_add(acc, r_mul(synth_col_major[(2u * k - 1u) * p.num_samples + n], c_re(ck)));
        acc = r_add(acc, r_mul(synth_col_major[(2u * k) * p.num_samples + n], c_im(ck)));
    }
    time_out[gid] = acc;
}

extern "C" __global__ void apft_forward_batch(
    const RealT* analysis_col_major,
    const RealT* time_in,
    Cplx* spec_out,
    ApftBatchParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_tones) { return; }
    unsigned int b = gid / p.num_tones;
    unsigned int k = gid - b * p.num_tones;
    unsigned int time_off = b * p.num_samples;

    if (k == 0u) {
        RealT acc = r_zero();
        for (unsigned int n = 0u; n < p.num_samples; ++n) {
            acc = r_add(acc, r_mul(analysis_col_major[n * p.num_dof], time_in[time_off + n]));
        }
        spec_out[gid] = c_make(acc, r_zero());
    } else {
        unsigned int col_re = 2u * k - 1u;
        unsigned int col_im = 2u * k;
        RealT acc_re = r_zero();
        RealT acc_im = r_zero();
        for (unsigned int n = 0u; n < p.num_samples; ++n) {
            RealT xn = time_in[time_off + n];
            unsigned int row_off = n * p.num_dof;
            acc_re = r_add(acc_re, r_mul(analysis_col_major[row_off + col_re], xn));
            acc_im = r_add(acc_im, r_mul(analysis_col_major[row_off + col_im], xn));
        }
        spec_out[gid] = c_make(acc_re, acc_im);
    }
}

// ---- 32x32 Bank-Conflict-Free Real Matrix Transpose & Batched DCT/DST Types I-IV ----

extern "C" __global__ __launch_bounds__(256)
void transpose_real_2d(const RealT* src, RealT* dst, TransposeParams p) {
#ifdef FURRIER_IS_F32
    __shared__ float tile[32][33];
#elif defined(FURRIER_IS_DS)
    __shared__ float tile_hi[32][33];
    __shared__ float tile_lo[32][33];
#else
    __shared__ double tile[32][33];
#endif
    unsigned int b = blockIdx.z;
    if (b >= p.batch) { return; }
    unsigned int mat_off = b * p.rows * p.cols;
    unsigned int x = blockIdx.x * 32u + threadIdx.x;
    unsigned int y0 = blockIdx.y * 32u + threadIdx.y;

    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int y = y0 + j;
        if (y < p.rows && x < p.cols) {
            RealT v = src[mat_off + y * p.cols + x];
#ifdef FURRIER_IS_DS
            tile_hi[threadIdx.y + j][threadIdx.x] = v.x;
            tile_lo[threadIdx.y + j][threadIdx.x] = v.y;
#else
            tile[threadIdx.y + j][threadIdx.x] = v;
#endif
        }
    }
    __syncthreads();

    unsigned int ox = blockIdx.y * 32u + threadIdx.x;
    unsigned int oy0 = blockIdx.x * 32u + threadIdx.y;
    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int oy = oy0 + j;
        if (oy < p.cols && ox < p.rows) {
#ifdef FURRIER_IS_DS
            RealT v = ds_make(tile_hi[threadIdx.x][threadIdx.y + j], tile_lo[threadIdx.x][threadIdx.y + j]);
#else
            RealT v = tile[threadIdx.x][threadIdx.y + j];
#endif
            dst[mat_off + oy * p.rows + ox] = v;
        }
    }
}

extern "C" __global__ void dct1_reflect(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    unsigned int m2 = 2u * (p.n - 1u);
    unsigned int out_base = b * m2;
    RealT v = src[gid];
    if (i == 0u || i == p.n - 1u) {
        RealT s0 = r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64);
        dst[out_base + i] = r_mul(v, s0);
    } else {
        dst[out_base + i] = v;
        dst[out_base + m2 - i] = v;
    }
}

extern "C" __global__ void dct1_extract(const Cplx* spec, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int k = gid % p.n;
    RealT s = (k == 0u || k == p.n - 1u)
        ? r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64)
        : r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = r_mul(c_re(spec[gid]), s);
}

extern "C" __global__ void dst1_reflect(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    unsigned int m2 = 2u * (p.n + 1u);
    unsigned int out_base = b * m2;
    if (i == 0u) {
        dst[out_base] = r_zero();
        dst[out_base + p.n + 1u] = r_zero();
    }
    RealT v = src[gid];
    dst[out_base + i + 1u] = v;
    dst[out_base + m2 - (i + 1u)] = r_neg(v);
}

extern "C" __global__ void dst1_extract(const Cplx* spec, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = r_mul(c_im(spec[b * p.spec_len + k + 1u]), s);
}

extern "C" __global__ void dct2_reorder(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    RealT v = src[gid];
    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = r_neg(v);
    }
    unsigned int dst_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    dst[b * p.n + dst_idx] = v;
}

extern "C" __global__ void dct2_post(const Cplx* spec, RealT* dst, const Cplx* twiddles, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int in_base = b * p.spec_len;
    unsigned int out_base = b * p.n;
    bool is_dst = (p.flags & 1u) != 0u;
    RealT two = r_from_ds_const(2.0f, 0.0f, 2.0);

    if (k == 0u) {
        RealT s0 = r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64);
        RealT y0 = r_mul(r_mul(two, c_re(spec[in_base])), s0);
        dst[out_base + (is_dst ? (p.n - 1u) : 0u)] = y0;
        return;
    }

    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    Cplx prod = c_mul(spec[in_base + k], twiddles[k]);
    RealT yk = r_mul(r_mul(two, c_re(prod)), sc);
    dst[out_base + (is_dst ? (p.n - 1u - k) : k)] = yk;

    if (2u * k != p.n) {
        RealT ynk = r_mul(r_mul(r_neg(two), c_im(prod)), sc);
        dst[out_base + (is_dst ? (k - 1u) : (p.n - k))] = ynk;
    }
}

extern "C" __global__ void dct3_pre(const RealT* src, Cplx* spec, const Cplx* twiddles, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int in_base = b * p.n;
    unsigned int out_base = b * p.spec_len;
    bool is_dst = (p.flags & 1u) != 0u;

    if (k == 0u) {
        unsigned int i0 = is_dst ? (p.n - 1u) : 0u;
        RealT s0 = r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64);
        spec[out_base] = c_make(r_mul(src[in_base + i0], s0), r_zero());
        return;
    }

    unsigned int ik = is_dst ? (p.n - 1u - k) : k;
    unsigned int ink = is_dst ? (k - 1u) : (p.n - k);
    Cplx z = c_make(src[in_base + ik], r_neg(src[in_base + ink]));
    spec[out_base + k] = c_mul(z, twiddles[k]);
}

extern "C" __global__ void dct3_unreorder(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    unsigned int src_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    RealT v = r_mul(src[b * p.n + src_idx], sc);
    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = r_neg(v);
    }
    dst[gid] = v;
}

extern "C" __global__ void dct4_even_pre(const RealT* src, Cplx* dst, const Cplx* pre_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int m = gid - b * p.spec_len;
    unsigned int in_base = b * p.n;
    RealT a = src[in_base + 2u * m];
    RealT bv = src[in_base + (p.n - 1u - 2u * m)];
    if ((p.flags & 1u) != 0u) { bv = r_neg(bv); }
    dst[gid] = c_mul(c_make(a, bv), pre_tw[m]);
}

extern "C" __global__ void dct4_even_post(const Cplx* src, RealT* dst, const Cplx* post_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int r = gid - b * p.spec_len;
    unsigned int out_base = b * p.n;
    Cplx w = c_mul(src[gid], post_tw[r]);
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    RealT y0 = r_mul(c_re(w), sc);
    RealT y1 = r_neg(r_mul(c_im(w), sc));
    if ((p.flags & 1u) != 0u) {
        dst[out_base + (p.n - 1u - 2u * r)] = y0;
        dst[out_base + 2u * r] = y1;
    } else {
        dst[out_base + 2u * r] = y0;
        dst[out_base + (p.n - 1u - 2u * r)] = y1;
    }
}

extern "C" __global__ void dct4_odd_pre(const RealT* src, Cplx* dst, const Cplx* pre_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int i = gid - b * p.spec_len;
    if (i < p.n) {
        RealT v = src[b * p.n + i];
        if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) { v = r_neg(v); }
        dst[gid] = c_scale(pre_tw[i], v);
    } else {
        dst[gid] = c_zero();
    }
}

extern "C" __global__ void dct4_odd_post(const Cplx* src, RealT* dst, const Cplx* post_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    Cplx w = c_mul(src[b * p.spec_len + k], post_tw[k]);
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    unsigned int out_idx = ((p.flags & 1u) != 0u) ? (p.n - 1u - k) : k;
    dst[b * p.n + out_idx] = r_mul(c_re(w), sc);
}
"#;

const KERNELS_F16_HIP: &str = r#"
// ---- FP16 storage (_Float16 packed half2 in uint) + FP32 compute accumulation FFT (N <= 8192) ----
struct Half2Bits {
    _Float16 re;
    _Float16 im;
};

__device__ __forceinline__ float2 h2_unpack(unsigned int raw) {
    Half2Bits h = *reinterpret_cast<const Half2Bits*>(&raw);
    return make_float2((float)h.re, (float)h.im);
}

__device__ __forceinline__ unsigned int h2_pack(float2 v) {
    Half2Bits h;
    h.re = (_Float16)v.x;
    h.im = (_Float16)v.y;
    return *reinterpret_cast<const unsigned int*>(&h);
}

__device__ __forceinline__ float2 f16_lds_load(const unsigned int* smem, unsigned int i) {
    return h2_unpack(smem[pad32(i)]);
}

__device__ __forceinline__ void f16_lds_store(unsigned int* smem, unsigned int i, float2 v) {
    smem[pad32(i)] = h2_pack(v);
}

__device__ __forceinline__ float2 f16_c_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 f16_c_sub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 f16_c_neg(float2 a) { return make_float2(-a.x, -a.y); }
__device__ __forceinline__ float2 f16_c_conj(float2 a) { return make_float2(a.x, -a.y); }
__device__ __forceinline__ float2 f16_c_mul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}
__device__ __forceinline__ float2 f16_c_scale(float2 a, float s) { return make_float2(a.x * s, a.y * s); }
__device__ __forceinline__ float2 f16_c_mul_i(float2 a) { return make_float2(-a.y, a.x); }
__device__ __forceinline__ float2 f16_c_mul_neg_i(float2 a) { return make_float2(a.y, -a.x); }
__device__ __forceinline__ float2 f16_shfl_xor(float2 v, int mask) {
    return make_float2(__shfl_xor(v.x, mask, 32), __shfl_xor(v.y, mask, 32));
}
__device__ __forceinline__ float2 f16_shfl(float2 v, int lane) {
    return make_float2(__shfl(v.x, lane, 32), __shfl(v.y, lane, 32));
}
__device__ __forceinline__ float2 f16_tw512(unsigned int k, bool inv) {
    float2 z = TW512_TBL[k & 255u];
    if ((k & 256u) != 0u) { z = f16_c_neg(z); }
    return inv ? f16_c_conj(z) : z;
}
__device__ __forceinline__ float2 f16_tw256(unsigned int k, bool inv) {
    return f16_tw512(k << 1, inv);
}

__device__ __forceinline__ void f16_bfly2(float2 v0, float2 v1, float2* out) {
    out[0] = f16_c_add(v0, v1);
    out[1] = f16_c_sub(v0, v1);
}
__device__ __forceinline__ void f16_bfly3(float2 v0, float2 v1, float2 v2, bool inv, float2* out) {
    float2 t1 = f16_c_add(v1, v2);
    float2 t2 = f16_c_sub(v1, v2);
    float s = inv ? 0.8660254037844386f : -0.8660254037844386f;
    float2 m1 = f16_c_sub(v0, f16_c_scale(t1, 0.5f));
    float2 m2 = f16_c_mul_i(f16_c_scale(t2, s));
    out[0] = f16_c_add(v0, t1);
    out[1] = f16_c_add(m1, m2);
    out[2] = f16_c_sub(m1, m2);
}
__device__ __forceinline__ void f16_bfly4(float2 v0, float2 v1, float2 v2, float2 v3, bool inv, float2* out) {
    float2 t0 = f16_c_add(v0, v2);
    float2 t1 = f16_c_sub(v0, v2);
    float2 t2 = f16_c_add(v1, v3);
    float2 t3 = f16_c_sub(v1, v3);
    float2 rot = inv ? f16_c_mul_i(t3) : f16_c_mul_neg_i(t3);
    out[0] = f16_c_add(t0, t2);
    out[1] = f16_c_add(t1, rot);
    out[2] = f16_c_sub(t0, t2);
    out[3] = f16_c_sub(t1, rot);
}
__device__ __forceinline__ void f16_bfly5(
    float2 v0, float2 v1, float2 v2, float2 v3, float2 v4, bool inv, float2* out)
{
    float2 t1 = f16_c_add(v1, v4);
    float2 t2 = f16_c_add(v2, v3);
    float2 t3 = f16_c_sub(v1, v4);
    float2 t4 = f16_c_sub(v2, v3);
    const float c1 = 0.30901699437494745f;
    const float c2 = -0.8090169943749475f;
    float s1 = inv ? 0.9510565162951535f : -0.9510565162951535f;
    float s2 = inv ? 0.5877852522924731f : -0.5877852522924731f;
    float2 r1 = f16_c_add(v0, f16_c_add(f16_c_scale(t1, c1), f16_c_scale(t2, c2)));
    float2 r2 = f16_c_add(v0, f16_c_add(f16_c_scale(t1, c2), f16_c_scale(t2, c1)));
    float2 i1 = f16_c_mul_i(f16_c_add(f16_c_scale(t3, s1), f16_c_scale(t4, s2)));
    float2 i2 = f16_c_mul_i(f16_c_sub(f16_c_scale(t3, s2), f16_c_scale(t4, s1)));
    out[0] = f16_c_add(v0, f16_c_add(t1, t2));
    out[1] = f16_c_add(r1, i1);
    out[4] = f16_c_sub(r1, i1);
    out[2] = f16_c_add(r2, i2);
    out[3] = f16_c_sub(r2, i2);
}
__device__ __forceinline__ void f16_bfly7(
    float2 v0, float2 v1, float2 v2, float2 v3, float2 v4, float2 v5, float2 v6, bool inv, float2* out)
{
    float2 t1 = f16_c_add(v1, v6), t2 = f16_c_add(v2, v5), t3 = f16_c_add(v3, v4);
    float2 d1 = f16_c_sub(v1, v6), d2 = f16_c_sub(v2, v5), d3 = f16_c_sub(v3, v4);
    const float c1 = 0.6234898018587336f, c2 = -0.2225209339563144f, c3 = -0.9009688679024191f;
    float s1 = inv ? 0.7818314824680298f : -0.7818314824680298f;
    float s2 = inv ? 0.9749279121818236f : -0.9749279121818236f;
    float s3 = inv ? 0.4338837391175581f : -0.4338837391175581f;
    float2 r1 = f16_c_add(v0, f16_c_add(f16_c_add(f16_c_scale(t1, c1), f16_c_scale(t2, c2)), f16_c_scale(t3, c3)));
    float2 r2 = f16_c_add(v0, f16_c_add(f16_c_add(f16_c_scale(t1, c2), f16_c_scale(t2, c3)), f16_c_scale(t3, c1)));
    float2 r3 = f16_c_add(v0, f16_c_add(f16_c_add(f16_c_scale(t1, c3), f16_c_scale(t2, c1)), f16_c_scale(t3, c2)));
    float2 i1 = f16_c_mul_i(f16_c_add(f16_c_add(f16_c_scale(d1, s1), f16_c_scale(d2, s2)), f16_c_scale(d3, s3)));
    float2 i2 = f16_c_mul_i(f16_c_sub(f16_c_sub(f16_c_scale(d1, s2), f16_c_scale(d2, s3)), f16_c_scale(d3, s1)));
    float2 i3 = f16_c_mul_i(f16_c_add(f16_c_sub(f16_c_scale(d1, s3), f16_c_scale(d2, s1)), f16_c_scale(d3, s2)));
    out[0] = f16_c_add(v0, f16_c_add(f16_c_add(t1, t2), t3));
    out[1] = f16_c_add(r1, i1); out[6] = f16_c_sub(r1, i1);
    out[2] = f16_c_add(r2, i2); out[5] = f16_c_sub(r2, i2);
    out[3] = f16_c_add(r3, i3); out[4] = f16_c_sub(r3, i3);
}
__device__ __forceinline__ void f16_bfly8(
    float2 v0, float2 v1, float2 v2, float2 v3, float2 v4, float2 v5, float2 v6, float2 v7, bool inv, float2* out)
{
    const float sqrt1_2 = 0.7071067811865476f;
    float2 e[4], o[4];
    f16_bfly4(v0, v2, v4, v6, inv, e);
    f16_bfly4(v1, v3, v5, v7, inv, o);
    float o1s = o[1].x + o[1].y, o1d = o[1].x - o[1].y;
    float2 u1 = make_float2((inv ? o1d : o1s) * sqrt1_2, (inv ? o1s : -o1d) * sqrt1_2);
    float2 u2 = inv ? f16_c_mul_i(o[2]) : f16_c_mul_neg_i(o[2]);
    float o3s = o[3].x + o[3].y, o3d = o[3].x - o[3].y;
    float2 u3 = make_float2((inv ? -o3s : -o3d) * sqrt1_2, (inv ? o3d : -o3s) * sqrt1_2);
    out[0] = f16_c_add(e[0], o[0]); out[4] = f16_c_sub(e[0], o[0]);
    out[1] = f16_c_add(e[1], u1);   out[5] = f16_c_sub(e[1], u1);
    out[2] = f16_c_add(e[2], u2);   out[6] = f16_c_sub(e[2], u2);
    out[3] = f16_c_add(e[3], u3);   out[7] = f16_c_sub(e[3], u3);
}

__device__ __forceinline__ void f16_bfly16(float2* v, bool inv) {
    float2 t0[4], t1[4], t2[4], t3[4];
    f16_bfly4(v[0], v[4], v[8],  v[12], inv, t0);
    f16_bfly4(v[1], v[5], v[9],  v[13], inv, t1);
    f16_bfly4(v[2], v[6], v[10], v[14], inv, t2);
    f16_bfly4(v[3], v[7], v[11], v[15], inv, t3);

    const float c8 = 0.9238795325112867f;
    const float s8 = inv ? 0.3826834323650898f : -0.3826834323650898f;
    const float c3 = 0.3826834323650898f;
    const float s3 = inv ? 0.9238795325112867f : -0.9238795325112867f;
    const float sq = 0.7071067811865475f;
    const float sq_i = inv ? sq : -sq;

    const float2 w1 = make_float2(c8, s8);
    const float2 w2 = make_float2(sq, sq_i);
    const float2 w3 = make_float2(c3, s3);
    const float2 w6 = make_float2(-sq, sq_i);
    const float2 w9 = make_float2(-c8, -s8);

    t1[1] = f16_c_mul(t1[1], w1);
    t2[1] = f16_c_mul(t2[1], w2);
    t3[1] = f16_c_mul(t3[1], w3);

    t1[2] = f16_c_mul(t1[2], w2);
    t2[2] = inv ? f16_c_mul_i(t2[2]) : f16_c_mul_neg_i(t2[2]);
    t3[2] = f16_c_mul(t3[2], w6);

    t1[3] = f16_c_mul(t1[3], w3);
    t2[3] = f16_c_mul(t2[3], w6);
    t3[3] = f16_c_mul(t3[3], w9);

    float2 r[4];
    f16_bfly4(t0[0], t1[0], t2[0], t3[0], inv, r);
    v[0] = r[0]; v[4] = r[1]; v[8]  = r[2]; v[12] = r[3];
    f16_bfly4(t0[1], t1[1], t2[1], t3[1], inv, r);
    v[1] = r[0]; v[5] = r[1]; v[9]  = r[2]; v[13] = r[3];
    f16_bfly4(t0[2], t1[2], t2[2], t3[2], inv, r);
    v[2] = r[0]; v[6] = r[1]; v[10] = r[2]; v[14] = r[3];
    f16_bfly4(t0[3], t1[3], t2[3], t3[3], inv, r);
    v[3] = r[0]; v[7] = r[1]; v[11] = r[2]; v[15] = r[3];
}

__device__ __forceinline__ float2 f16_w32_fft32(float2 x, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    { float2 o = f16_shfl_xor(x, 16); bool hi = (lane & 16u) != 0u; x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); if ((lane & 24u) == 24u) { x = inv ? f16_c_mul_i(x) : f16_c_mul_neg_i(x); } }
    { float2 o = f16_shfl_xor(x, 8);  bool hi = (lane & 8u) != 0u;  x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); }
    { unsigned int k1 = ((lane >> 4) & 1u) | ((lane >> 2) & 2u); x = f16_c_mul(x, f16_tw256((k1 * (lane & 7u)) << 3, inv)); }
    {
        float2 o = f16_shfl_xor(x, 4);
        bool hi = (lane & 4u) != 0u;
        x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o);
        if ((lane & 5u) == 5u) {
            const float sq = 0.7071067811865475f;
            float s = x.x + x.y, d = x.x - x.y;
            bool is3 = (lane & 2u) != 0u;
            float nr = !is3 ? (inv ? d : s) : (inv ? -s : -d);
            float ni = !is3 ? (inv ? s : -d) : (inv ? d : -s);
            x = make_float2(nr * sq, ni * sq);
        } else if ((lane & 7u) == 6u) {
            x = inv ? f16_c_mul_i(x) : f16_c_mul_neg_i(x);
        }
    }
    { float2 o = f16_shfl_xor(x, 2);  bool hi = (lane & 2u) != 0u;  x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); if ((lane & 3u) == 3u) { x = inv ? f16_c_mul_i(x) : f16_c_mul_neg_i(x); } }
    { float2 o = f16_shfl_xor(x, 1);  bool hi = (lane & 1u) != 0u;  x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); }
    unsigned int rev5 = ((lane & 1u) << 4) | ((lane & 2u) << 2) | (lane & 4u) | ((lane & 8u) >> 2) | ((lane & 16u) >> 4);
    return f16_shfl(x, (int)rev5);
}

extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_32(unsigned int* data, Wave32FftParams p) {
    unsigned int wid = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    if (bid >= p.batch) { return; }
    unsigned int idx = bid * 32u + lane;
    float2 x = f16_w32_fft32(h2_unpack(data[idx]), p.inverse != 0u);
    data[idx] = h2_pack(f16_c_scale(x, p.scale_hi));
}

// N = 64 FP16: 8 x 8 (32 FFTs / 256-thr blk, 1 barrier, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_64(unsigned int* data, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 32u + fid;
    unsigned int w_off = fid * 64u;
    bool inv = (p.inverse != 0u);
    float2 v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 64u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = h2_unpack(data[base + e * 8u + lt]); }
        f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { f16_lds_store(smem, w_off + e * 8u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 64u;
        float s = p.scale_hi;
        v[0] = f16_lds_load(smem, w_off + lt * 8u);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, w_off + lt * 8u + e), f16_tw512((e * lt) << 3, inv));
        }
        f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 8u + lt] = h2_pack(f16_c_scale(v[e], s)); }
    }
}

// N = 128 FP16: 16 x 8 (32 FFTs / 256-thr blk, 1 barrier, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_128(unsigned int* data, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 32u + fid;
    unsigned int w_off = fid * 128u;
    bool inv = (p.inverse != 0u);
    float2 v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 8u + lt]); }
        f16_bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, w_off + e * 8u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        float s = p.scale_hi;
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 8u + lt;
            float2* vp = &v[u * 8u];
            vp[0] = f16_lds_load(smem, w_off + j * 8u);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                vp[e] = f16_c_mul(f16_lds_load(smem, w_off + j * 8u + e), f16_tw512((e * j) << 2, inv));
            }
            f16_bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 16u + j] = h2_pack(f16_c_scale(vp[e], s)); }
        }
    }
}

// N = 256 FP16: 16 x 16 (16 FFTs / 256-thr blk, 1 barrier, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_256(unsigned int* data, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 4;
    unsigned int lt = tid & 15u;
    unsigned int bid = blockIdx.x * 16u + fid;
    unsigned int w_off = fid * 256u;
    bool inv = (p.inverse != 0u);
    float2 v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 16u + lt]); }
        f16_bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, w_off + e * 16u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        float s = p.scale_hi;
        v[0] = f16_lds_load(smem, w_off + lt * 16u);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, w_off + lt * 16u + e), f16_tw512((e * lt) << 1, inv));
        }
        f16_bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 16u + lt] = h2_pack(f16_c_scale(v[e], s)); }
    }
}

// N = 512 FP16: 8 x 8 x 8 (4 FFTs / 256-thr blk, 3 barriers, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_512(unsigned int* data, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int bid = blockIdx.x * 4u + fid;
    unsigned int w_off = fid * 512u;
    bool inv = (p.inverse != 0u);
    float2 v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 512u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = h2_unpack(data[base + e * 64u + lt]); }
        f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { f16_lds_store(smem, w_off + e * 64u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int j = lt >> 3;
        unsigned int lane = lt & 7u;
        unsigned int sb = w_off + j * 64u + lane;
        v[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, sb + e * 8u), f16_tw512((e * j) << 3, inv));
        }
        f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { f16_lds_store(smem, w_off + e * 64u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 512u;
        float s = p.scale_hi;
        unsigned int sb = w_off + lt * 8u;
        v[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, sb + e), f16_tw512(e * lt, inv));
        }
        f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 64u + lt] = h2_pack(f16_c_scale(v[e], s)); }
    }
}

// N = 1024 FP16: 16 x 8 x 8 (4 FFTs / 256-thr blk, 3 barriers, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_1024(unsigned int* data, const float2* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int bid = blockIdx.x * 4u + fid;
    unsigned int w_off = fid * 1024u;
    bool inv = (p.inverse != 0u);
    float2 v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 1024u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 64u + lt]); }
        f16_bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, w_off + e * 64u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int idx = u * 64u + lt;
            unsigned int j = idx >> 3;
            unsigned int lane = idx & 7u;
            unsigned int sb = w_off + j * 64u + lane;
            float2* vp = &v[u * 8u];
            vp[0] = f16_lds_load(smem, sb);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                vp[e] = f16_c_mul(f16_lds_load(smem, sb + e * 8u), f16_tw512((e * j) << 2, inv));
            }
            f16_bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int idx = u * 64u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { f16_lds_store(smem, w_off + e * 128u + idx, v[u * 8u + e]); }
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 1024u;
        float s = p.scale_hi;
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 64u + lt;
            unsigned int sb = w_off + j * 8u;
            float2* vp = &v[u * 8u];
            vp[0] = f16_lds_load(smem, sb);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                float2 w = tw_final[(e - 1u) * 128u + j];
                if (inv) { w = f16_c_conj(w); }
                vp[e] = f16_c_mul(f16_lds_load(smem, sb + e), w);
            }
            f16_bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 128u + j] = h2_pack(f16_c_scale(vp[e], s)); }
        }
    }
}

// N = 2048 FP16: 16 x 16 x 8 (2 FFTs / 256-thr blk, 3 barriers, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_2048(unsigned int* data, const float2* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid >> 7;
    unsigned int lt = tid & 127u;
    unsigned int bid = blockIdx.x * 2u + fid;
    unsigned int w_off = fid * 2048u;
    bool inv = (p.inverse != 0u);
    float2 v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 2048u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 128u + lt]); }
        f16_bfly16(v, inv);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, w_off + e * 128u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int j = lt >> 3;
        unsigned int lane = lt & 7u;
        unsigned int sb = w_off + j * 128u + lane;
        v[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, sb + e * 8u), f16_tw512((e * j) << 1, inv));
        }
        f16_bfly16(v, inv);
    }
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, w_off + e * 128u + lt, v[e]); }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 2048u;
        float s = p.scale_hi;
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 128u + lt;
            unsigned int sb = w_off + j * 8u;
            float2* vp = &v[u * 8u];
            vp[0] = f16_lds_load(smem, sb);
            #pragma unroll
            for (unsigned int e = 1u; e < 8u; ++e) {
                float2 w = tw_final[(e - 1u) * 256u + j];
                if (inv) { w = f16_c_conj(w); }
                vp[e] = f16_c_mul(f16_lds_load(smem, sb + e), w);
            }
            f16_bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 256u + j] = h2_pack(f16_c_scale(vp[e], s)); }
        }
    }
}

// N = 4096 FP16: 16 x 16 x 16 (1 FFT / 256-thr blk, 3 barriers, 0 shuffles!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_4096(unsigned int* data, const float2* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int base = bid * 4096u;
    bool inv = (p.inverse != 0u);
    float s = p.scale_hi;

    float2 v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 256u + tid]); }
    f16_bfly16(v, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, e * 256u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int j = tid >> 4;
        unsigned int lane = tid & 15u;
        unsigned int sb = j * 256u + lane;
        v[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, sb + e * 16u), f16_tw512((e * j) << 1, inv));
        }
        f16_bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, e * 256u + tid, v[e]); }
    __syncthreads();
    {
        unsigned int sb = tid * 16u;
        v[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            float2 w = tw_final[(e - 1u) * 256u + tid];
            if (inv) { w = f16_c_conj(w); }
            v[e] = f16_c_mul(f16_lds_load(smem, sb + e), w);
        }
        f16_bfly16(v, inv);
    }
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 256u + tid] = h2_pack(f16_c_scale(v[e], s)); }
}

// N = 8192 FP16: 16 x 16 x 8 x 4 (1 FFT / 512-thr blk, 5 barriers, 0 shuffles!)
// tw_final packs Stage 2 [0..7*256) and Stage 3 [1792..1792 + 3*2048).
extern "C" __global__ __launch_bounds__(512)
void fft_f16_w32_8192(unsigned int* data, const float2* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int base = bid * 8192u;
    bool inv = (p.inverse != 0u);
    float s = p.scale_hi;

    float2 v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 512u + tid]); }
    f16_bfly16(v, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, e * 512u + tid, v[e]); }
    __syncthreads();
    // Stage 1: r = 16, m = 16, q = 32
    {
        unsigned int j = tid >> 5;
        unsigned int lane = tid & 31u;
        unsigned int sb = j * 512u + lane;
        v[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 16u; ++e) {
            v[e] = f16_c_mul(f16_lds_load(smem, sb + e * 32u), f16_tw512((e * j) << 1, inv));
        }
        f16_bfly16(v, inv);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { f16_lds_store(smem, e * 512u + tid, v[e]); }
    __syncthreads();
    // Stage 2: r = 8, m = 256, q = 4 (1024 butterflies -> 2 per thread)
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 512u + tid;
        unsigned int j = idx >> 2;
        unsigned int lane = idx & 3u;
        unsigned int sb = j * 32u + lane;
        float2* vp = &v[u * 8u];
        vp[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            float2 w = tw_final[(e - 1u) * 256u + j];
            if (inv) { w = f16_c_conj(w); }
            vp[e] = f16_c_mul(f16_lds_load(smem, sb + e * 4u), w);
        }
        f16_bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 512u + tid;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { f16_lds_store(smem, e * 1024u + idx, v[u * 8u + e]); }
    }
    __syncthreads();
    // Stage 3: r = 4, m = 2048, q = 1 (2048 butterflies -> 4 per thread)
    const float2* tw_s3 = tw_final + 1792u;
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        unsigned int j = u * 512u + tid;
        unsigned int sb = j * 4u;
        float2* vp = &v[u * 4u];
        vp[0] = f16_lds_load(smem, sb);
        #pragma unroll
        for (unsigned int e = 1u; e < 4u; ++e) {
            float2 w = tw_s3[(e - 1u) * 2048u + j];
            if (inv) { w = f16_c_conj(w); }
            vp[e] = f16_c_mul(f16_lds_load(smem, sb + e), w);
        }
        f16_bfly4(vp[0], vp[1], vp[2], vp[3], inv, vp);
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 2048u + j] = h2_pack(f16_c_scale(vp[e], s)); }
    }
}

// General 7-smooth FP16 single-pass LDS mixed-radix (N <= 4096, FP32 compute, half2 LDS)
extern "C" __global__ void fft_f16_lds_mixed(
    unsigned int* data, const float2* twiddles, LdsMixedParams p)
{
    extern __shared__ unsigned int smem[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    unsigned int n = p.n;
    unsigned int base = bid * n;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < n; i += tgs) {
        smem[pad32(i)] = data[base + i];
    }
    __syncthreads();

    unsigned int src_off = 0u;
    unsigned int dst_off = n;

    for (unsigned int st = 0u; st < p.num_stages; ++st) {
        unsigned int r = p.radices[st];
        unsigned int m = p.ms[st];
        unsigned int q = p.qs[st];
        unsigned int tw_off = p.tw_offsets[st];
        unsigned int mq = m * q;
        unsigned int bf = n / r;

        for (unsigned int idx = tid; idx < bf; idx += tgs) {
            unsigned int j = idx / q;
            unsigned int lane = idx - j * q;
            unsigned int sbase = src_off + j * (r * q) + lane;
            unsigned int dbase = dst_off + j * q + lane;

            if (r == 8u) {
                unsigned int tw_i = tw_off + 7u * j;
                float2 w1 = twiddles[tw_i], w2 = twiddles[tw_i + 1u], w3 = twiddles[tw_i + 2u],
                       w4 = twiddles[tw_i + 3u], w5 = twiddles[tw_i + 4u], w6 = twiddles[tw_i + 5u],
                       w7 = twiddles[tw_i + 6u];
                if (inv) { w1=f16_c_conj(w1); w2=f16_c_conj(w2); w3=f16_c_conj(w3); w4=f16_c_conj(w4); w5=f16_c_conj(w5); w6=f16_c_conj(w6); w7=f16_c_conj(w7); }
                float2 out[8];
                f16_bfly8(
                    f16_lds_load(smem, sbase),
                    f16_c_mul(f16_lds_load(smem, sbase + q), w1),
                    f16_c_mul(f16_lds_load(smem, sbase + 2u * q), w2),
                    f16_c_mul(f16_lds_load(smem, sbase + 3u * q), w3),
                    f16_c_mul(f16_lds_load(smem, sbase + 4u * q), w4),
                    f16_c_mul(f16_lds_load(smem, sbase + 5u * q), w5),
                    f16_c_mul(f16_lds_load(smem, sbase + 6u * q), w6),
                    f16_c_mul(f16_lds_load(smem, sbase + 7u * q), w7),
                    inv, out);
                for (unsigned int k = 0u; k < 8u; ++k) { f16_lds_store(smem, dbase + k * mq, out[k]); }
            } else if (r == 4u) {
                unsigned int tw_i = tw_off + 3u * j;
                float2 w1 = twiddles[tw_i], w2 = twiddles[tw_i + 1u], w3 = twiddles[tw_i + 2u];
                if (inv) { w1=f16_c_conj(w1); w2=f16_c_conj(w2); w3=f16_c_conj(w3); }
                float2 out[4];
                f16_bfly4(
                    f16_lds_load(smem, sbase),
                    f16_c_mul(f16_lds_load(smem, sbase + q), w1),
                    f16_c_mul(f16_lds_load(smem, sbase + 2u * q), w2),
                    f16_c_mul(f16_lds_load(smem, sbase + 3u * q), w3),
                    inv, out);
                for (unsigned int k = 0u; k < 4u; ++k) { f16_lds_store(smem, dbase + k * mq, out[k]); }
            } else if (r == 2u) {
                float2 w1 = twiddles[tw_off + j];
                if (inv) { w1 = f16_c_conj(w1); }
                float2 out[2];
                f16_bfly2(f16_lds_load(smem, sbase), f16_c_mul(f16_lds_load(smem, sbase + q), w1), out);
                f16_lds_store(smem, dbase, out[0]);
                f16_lds_store(smem, dbase + mq, out[1]);
            } else if (r == 3u) {
                unsigned int tw_i = tw_off + 2u * j;
                float2 w1 = twiddles[tw_i], w2 = twiddles[tw_i + 1u];
                if (inv) { w1=f16_c_conj(w1); w2=f16_c_conj(w2); }
                float2 out[3];
                f16_bfly3(f16_lds_load(smem, sbase), f16_c_mul(f16_lds_load(smem, sbase + q), w1), f16_c_mul(f16_lds_load(smem, sbase + 2u * q), w2), inv, out);
                for (unsigned int k = 0u; k < 3u; ++k) { f16_lds_store(smem, dbase + k * mq, out[k]); }
            } else if (r == 5u) {
                unsigned int tw_i = tw_off + 4u * j;
                float2 w1 = twiddles[tw_i], w2 = twiddles[tw_i + 1u], w3 = twiddles[tw_i + 2u], w4 = twiddles[tw_i + 3u];
                if (inv) { w1=f16_c_conj(w1); w2=f16_c_conj(w2); w3=f16_c_conj(w3); w4=f16_c_conj(w4); }
                float2 out[5];
                f16_bfly5(
                    f16_lds_load(smem, sbase),
                    f16_c_mul(f16_lds_load(smem, sbase + q), w1),
                    f16_c_mul(f16_lds_load(smem, sbase + 2u * q), w2),
                    f16_c_mul(f16_lds_load(smem, sbase + 3u * q), w3),
                    f16_c_mul(f16_lds_load(smem, sbase + 4u * q), w4),
                    inv, out);
                for (unsigned int k = 0u; k < 5u; ++k) { f16_lds_store(smem, dbase + k * mq, out[k]); }
            } else {
                unsigned int tw_i = tw_off + 6u * j;
                float2 w1 = twiddles[tw_i], w2 = twiddles[tw_i + 1u], w3 = twiddles[tw_i + 2u],
                       w4 = twiddles[tw_i + 3u], w5 = twiddles[tw_i + 4u], w6 = twiddles[tw_i + 5u];
                if (inv) { w1=f16_c_conj(w1); w2=f16_c_conj(w2); w3=f16_c_conj(w3); w4=f16_c_conj(w4); w5=f16_c_conj(w5); w6=f16_c_conj(w6); }
                float2 out[7];
                f16_bfly7(
                    f16_lds_load(smem, sbase),
                    f16_c_mul(f16_lds_load(smem, sbase + q), w1),
                    f16_c_mul(f16_lds_load(smem, sbase + 2u * q), w2),
                    f16_c_mul(f16_lds_load(smem, sbase + 3u * q), w3),
                    f16_c_mul(f16_lds_load(smem, sbase + 4u * q), w4),
                    f16_c_mul(f16_lds_load(smem, sbase + 5u * q), w5),
                    f16_c_mul(f16_lds_load(smem, sbase + 6u * q), w6),
                    inv, out);
                for (unsigned int k = 0u; k < 7u; ++k) { f16_lds_store(smem, dbase + k * mq, out[k]); }
            }
        }
        __syncthreads();
        unsigned int tmp = src_off; src_off = dst_off; dst_off = tmp;
    }

    float s = p.scale_hi;
    for (unsigned int i = tid; i < n; i += tgs) {
        data[base + i] = h2_pack(f16_c_scale(f16_lds_load(smem, src_off + i), s));
    }
}

extern "C" __global__ void scale_copy_f16(const unsigned int* src, unsigned int* dst, ScaleCopyParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) { return; }
    dst[gid] = h2_pack(f16_c_scale(h2_unpack(src[gid]), p.scale_hi));
}
"#;

/// Full HIP C++ source module for native `FP32` FFT and DSP kernels.
pub(crate) fn source_f32() -> String {
    let tw = gen_tw512_table_f32();
    format!("{COMMON_PARAMS_HIP}\n{tw}\n{PREAMBLE_F32}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for ~48-bit `ds_float2` (`-ffp-contract=off`) FFT and DSP kernels.
pub(crate) fn source_ds() -> String {
    let tw = gen_tw512_table_ds();
    format!("{DS_FLOAT2_HIP_HEADER}\n{COMMON_PARAMS_HIP}\n{tw}\n{PREAMBLE_DS}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for native IEEE-754 `FP64` (CDNA) FFT and DSP kernels.
pub(crate) fn source_f64() -> String {
    let tw = gen_tw512_table_f64();
    format!("{COMMON_PARAMS_HIP}\n{tw}\n{PREAMBLE_F64}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for `FP16` (`_Float16` packed `half2`) FFT kernels with `FP32` compute.
pub(crate) fn source_f16() -> String {
    let tw = gen_tw512_table_f32();
    format!("{COMMON_PARAMS_HIP}\n{tw}\n{KERNELS_F16_HIP}")
}
