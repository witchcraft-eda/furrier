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

fn gen_tw256_table_f32() -> String {
    let mut s = String::from("__device__ __constant__ float2 TW256_TBL[128] = {\n");
    for k in 0..128usize {
        let angle_pi = (2.0 * (k as f64)) / 256.0;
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

fn gen_tw256_table_ds() -> String {
    let mut s = String::from("__device__ __constant__ float4 TW256_TBL[128] = {\n");
    for k in 0..128usize {
        let angle_pi = (2.0 * (k as f64)) / 256.0;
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

fn gen_tw256_table_f64() -> String {
    let mut s = String::from("__device__ __constant__ double2 TW256_TBL[128] = {\n");
    for k in 0..128usize {
        let angle_pi = (2.0 * (k as f64)) / 256.0;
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
// ---- Constant W_256 lookup (covers W_16, W_32, W_64, W_128, W_256 in registers) ----
__device__ __forceinline__ Cplx tw256(unsigned int k, bool inv) {
    Cplx z = TW256_TBL[k & 127u];
    if ((k & 128u) != 0u) { z = c_neg(z); }
    return inv ? c_conj(z) : z;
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

// ---- RDNA 4 wave32 intra-wavefront radix-4x4 / radix-4x8 shuffle butterflies ----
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

// ---- Pure wave32 multi-FFT-per-block kernel for N = 32, 64, 128, 256 ----

extern "C" __global__ void fft_w32_32(Cplx* data, Wave32FftParams p) {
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

template<unsigned int N_LEN>
__device__ __forceinline__ void fft_w32_small_impl(Cplx* data, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int E = N_LEN / 32u;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int waves_per_blk = blockDim.x >> 5;
    unsigned int bid = blockIdx.x * waves_per_blk + wid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = wid * N_LEN;

    if (bid < p.batch) {
        unsigned int base = bid * N_LEN;
        #pragma unroll
        for (unsigned int e = 0u; e < E; ++e) {
            unsigned int pos = e * 32u + lane;
            lds_store(smem_raw, p_cap, w_off + pos, data[base + pos]);
        }
    }
    __syncthreads();

    if (bid < p.batch) {
        Cplx v[E];
        #pragma unroll
        for (unsigned int e = 0u; e < E; ++e) {
            v[e] = lds_load(smem_raw, p_cap, w_off + lane * E + e);
        }
        wave32_fft_pow2<N_LEN>(v, p.inverse != 0u);
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        unsigned int base = bid * N_LEN;
        #pragma unroll
        for (unsigned int k_hi = 0u; k_hi < E; ++k_hi) {
            data[base + k_hi * 32u + lane] = c_scale(v[k_hi], s);
        }
    }
}

extern "C" __global__ void fft_w32_64(Cplx* data, Wave32FftParams p) {
    fft_w32_small_impl<64u>(data, p);
}

extern "C" __global__ void fft_w32_128(Cplx* data, Wave32FftParams p) {
    fft_w32_small_impl<128u>(data, p);
}

extern "C" __global__ void fft_w32_256(Cplx* data, Wave32FftParams p) {
    fft_w32_small_impl<256u>(data, p);
}

// ---- Single-pass 1x SoA pad32 LDS + wave32 core (N = N1 * N2, blockDim.x = 256) ----
// Transforms sbuf[0..N-1] in place, leaving in-order X[0..N-1] in sbuf[pad32(0..N-1)].
template<unsigned int N1, unsigned int N2>
__device__ __forceinline__ void wave32_lds_core(
    unsigned char* smem_raw,
    unsigned int p_cap,
    const Cplx* twiddles,
    bool inv)
{
    constexpr unsigned int E2 = N2 / 32u;
    constexpr unsigned int ROWS_PER_WAVE = N1 / 8u;
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;

    // Pass 1: N2 column FFTs of length N1 + W_N^{k1 * n2} twiddle multiply
    if constexpr (N1 == 16u) {
        unsigned int hid = tid >> 4;
        unsigned int l16 = tid & 15u;
        #pragma unroll
        for (unsigned int n2 = hid; n2 < N2; n2 += 16u) {
            Cplx x = lds_load(smem_raw, p_cap, l16 * N2 + n2);
            x = wave32_fft16(x, inv);
            Cplx w = twiddles[l16 * N2 + n2];
            if (inv) { w = c_conj(w); }
            lds_store(smem_raw, p_cap, l16 * N2 + n2, c_mul(x, w));
        }
    } else {
        constexpr unsigned int E1 = N1 / 32u;
        for (unsigned int n2 = wid; n2 < N2; n2 += 8u) {
            Cplx v[E1];
            #pragma unroll
            for (unsigned int e = 0u; e < E1; ++e) {
                v[e] = lds_load(smem_raw, p_cap, (lane * E1 + e) * N2 + n2);
            }
            wave32_fft_pow2<N1>(v, inv);
            #pragma unroll
            for (unsigned int k_hi = 0u; k_hi < E1; ++k_hi) {
                unsigned int k1 = k_hi * 32u + lane;
                Cplx w = twiddles[k1 * N2 + n2];
                if (inv) { w = c_conj(w); }
                lds_store(smem_raw, p_cap, k1 * N2 + n2, c_mul(v[k_hi], w));
            }
        }
    }
    __syncthreads();

    // Pass 2: N1 row FFTs of length N2 held in registers, then transposed back to sbuf
    Cplx regs[ROWS_PER_WAVE * E2];
    #pragma unroll
    for (unsigned int r_idx = 0u; r_idx < ROWS_PER_WAVE; ++r_idx) {
        unsigned int k1 = wid + r_idx * 8u;
        Cplx v[E2];
        #pragma unroll
        for (unsigned int e = 0u; e < E2; ++e) {
            v[e] = lds_load(smem_raw, p_cap, k1 * N2 + lane * E2 + e);
        }
        wave32_fft_pow2<N2>(v, inv);
        #pragma unroll
        for (unsigned int k_hi = 0u; k_hi < E2; ++k_hi) {
            regs[r_idx * E2 + k_hi] = v[k_hi];
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int r_idx = 0u; r_idx < ROWS_PER_WAVE; ++r_idx) {
        unsigned int k1 = wid + r_idx * 8u;
        #pragma unroll
        for (unsigned int k_hi = 0u; k_hi < E2; ++k_hi) {
            unsigned int k2 = k_hi * 32u + lane;
            lds_store(smem_raw, p_cap, k2 * N1 + k1, regs[r_idx * E2 + k_hi]);
        }
    }
    __syncthreads();
}

template<unsigned int N1, unsigned int N2>
__device__ __forceinline__ void fft_w32_lds_entry(
    Cplx* data, const Cplx* twiddles, Wave32FftParams p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int N_LEN = N1 * N2;
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int base = bid * N_LEN;
    unsigned int p_cap = p.p_cap;

    for (unsigned int i = tid; i < N_LEN; i += 256u) {
        lds_store(smem_raw, p_cap, i, data[base + i]);
    }
    __syncthreads();

    wave32_lds_core<N1, N2>(smem_raw, p_cap, twiddles, p.inverse != 0u);

    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    for (unsigned int i = tid; i < N_LEN; i += 256u) {
        data[base + i] = c_scale(lds_load(smem_raw, p_cap, i), s);
    }
}

extern "C" __global__ void fft_w32_512(Cplx* data, const Cplx* twiddles, Wave32FftParams p) {
    fft_w32_lds_entry<16u, 32u>(data, twiddles, p);
}

extern "C" __global__ void fft_w32_1024(Cplx* data, const Cplx* twiddles, Wave32FftParams p) {
    fft_w32_lds_entry<32u, 32u>(data, twiddles, p);
}

extern "C" __global__ void fft_w32_2048(Cplx* data, const Cplx* twiddles, Wave32FftParams p) {
    fft_w32_lds_entry<64u, 32u>(data, twiddles, p);
}

#ifdef FURRIER_IS_F32
extern "C" __global__ void fft_w32_4096(Cplx* data, const Cplx* twiddles, Wave32FftParams p) {
    fft_w32_lds_entry<64u, 64u>(data, twiddles, p);
}
#endif

// ---- Fused single-pass even RFFT / IRFFT using wave32 LDS (ZERO scratch, 1 launch!) ----

template<unsigned int N1, unsigned int N2>
__device__ __forceinline__ void rfft_even_w32_entry(
    const Cplx* real_as_cplx,
    Cplx* spec_out,
    const Cplx* fft_twiddles,
    const Cplx* half_twiddles,
    RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int H = N1 * N2;
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    unsigned int in_base = bid * H;
    unsigned int out_base = bid * (H + 1u);

    for (unsigned int i = tid; i < H; i += 256u) {
        lds_store(smem_raw, p_cap, i, real_as_cplx[in_base + i]);
    }
    __syncthreads();

    wave32_lds_core<N1, N2>(smem_raw, p_cap, fft_twiddles, false);

    RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
    for (unsigned int k = tid; k <= H; k += 256u) {
        if (k == 0u) {
            Cplx z0 = lds_load(smem_raw, p_cap, 0u);
            spec_out[out_base] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
        } else if (k == H) {
            Cplx z0 = lds_load(smem_raw, p_cap, 0u);
            spec_out[out_base + H] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
        } else {
            Cplx a = lds_load(smem_raw, p_cap, k);
            Cplx bval = c_conj(lds_load(smem_raw, p_cap, H - k));
            Cplx even_part = c_scale(c_add(a, bval), half_v);
            RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
            RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
            Cplx odd_part = c_make(odd_re, odd_im);
            spec_out[out_base + k] = c_add(even_part, c_mul(odd_part, half_twiddles[k]));
        }
    }
}

template<unsigned int N1, unsigned int N2>
__device__ __forceinline__ void irfft_even_w32_entry(
    const Cplx* spec_in,
    Cplx* real_as_cplx_out,
    const Cplx* fft_twiddles,
    const Cplx* half_twiddles,
    RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int H = N1 * N2;
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    unsigned int sbase = bid * (H + 1u);
    unsigned int obase = bid * H;

    for (unsigned int k = tid; k < H; k += 256u) {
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
        lds_store(smem_raw, p_cap, k, z);
    }
    __syncthreads();

    wave32_lds_core<N1, N2>(smem_raw, p_cap, fft_twiddles, true);

    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    for (unsigned int i = tid; i < H; i += 256u) {
        real_as_cplx_out[obase + i] = c_scale(lds_load(smem_raw, p_cap, i), s);
    }
}

extern "C" __global__ void rfft_even_w32_512(
    const Cplx* rin, Cplx* sout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ rfft_even_w32_entry<16u, 32u>(rin, sout, ftw, htw, p); }

extern "C" __global__ void rfft_even_w32_1024(
    const Cplx* rin, Cplx* sout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ rfft_even_w32_entry<32u, 32u>(rin, sout, ftw, htw, p); }

extern "C" __global__ void rfft_even_w32_2048(
    const Cplx* rin, Cplx* sout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ rfft_even_w32_entry<64u, 32u>(rin, sout, ftw, htw, p); }

extern "C" __global__ void irfft_even_w32_512(
    const Cplx* sin_b, Cplx* rout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ irfft_even_w32_entry<16u, 32u>(sin_b, rout, ftw, htw, p); }

extern "C" __global__ void irfft_even_w32_1024(
    const Cplx* sin_b, Cplx* rout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ irfft_even_w32_entry<32u, 32u>(sin_b, rout, ftw, htw, p); }

extern "C" __global__ void irfft_even_w32_2048(
    const Cplx* sin_b, Cplx* rout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ irfft_even_w32_entry<64u, 32u>(sin_b, rout, ftw, htw, p); }

#ifdef FURRIER_IS_F32
extern "C" __global__ void rfft_even_w32_4096(
    const Cplx* rin, Cplx* sout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ rfft_even_w32_entry<64u, 64u>(rin, sout, ftw, htw, p); }

extern "C" __global__ void irfft_even_w32_4096(
    const Cplx* sin_b, Cplx* rout, const Cplx* ftw, const Cplx* htw, RfftWave32Params p)
{ irfft_even_w32_entry<64u, 64u>(sin_b, rout, ftw, htw, p); }
#endif

// ---- 2-Pass Fused 4-Step wave32 FFT for large pow2 (4096..65536, ONLY 2 launches!) ----

// Pass 1: src[b, N1, N2] -> length-N1 FFT + W_N^{k1*n2} + transposed coalesced store -> dst[b, N2, N1]
template<unsigned int N1, unsigned int TILE_T, unsigned int BLK_X>
__device__ __forceinline__ void fft_fs_pass1_impl(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, FourStepPassParams p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int E1 = N1 / 32u;
    constexpr unsigned int WAVES = BLK_X >> 5;
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int c0 = blockIdx.x * TILE_T;
    unsigned int n2_len = p.n2;
    unsigned int total_n = N1 * n2_len;
    unsigned int base = b * total_n;
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;

    for (unsigned int idx = tid; idx < N1 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = c0 + c;
        Cplx val = (col < n2_len) ? src[base + r * n2_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * N1 + r, val);
    }
    __syncthreads();

    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    bool inv = (p.inverse != 0u);
    for (unsigned int c = wid; c < TILE_T; c += WAVES) {
        unsigned int col = c0 + c;
        if (col < n2_len) {
            Cplx v[E1];
            #pragma unroll
            for (unsigned int e = 0u; e < E1; ++e) {
                v[e] = lds_load(smem_raw, p_cap, c * N1 + lane * E1 + e);
            }
            wave32_fft_pow2<N1>(v, inv);
            unsigned int tw_row = col * N1;
            unsigned int out_row = base + col * N1;
            #pragma unroll
            for (unsigned int k_hi = 0u; k_hi < E1; ++k_hi) {
                unsigned int k1 = k_hi * 32u + lane;
                Cplx w = twiddles[tw_row + k1];
                if (inv) { w = c_conj(w); }
                dst[out_row + k1] = c_mul(v[k_hi], w);
            }
        }
    }
}

// Pass 2: src[b, N2, N1] -> length-N2 FFT + scale -> coalesced store dst[b, N2, N1] (in-order X!)
template<unsigned int N2, unsigned int TILE_T, unsigned int BLK_X>
__device__ __forceinline__ void fft_fs_pass2_impl(
    const Cplx* src, Cplx* dst, FourStepPassParams p)
{
    extern __shared__ unsigned char smem_raw[];
    constexpr unsigned int E2 = N2 / 32u;
    constexpr unsigned int WAVES = BLK_X >> 5;
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int k0 = blockIdx.x * TILE_T;
    unsigned int n1_len = p.n1;
    unsigned int total_n = n1_len * N2;
    unsigned int base = b * total_n;
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;

    for (unsigned int idx = tid; idx < N2 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = k0 + c;
        Cplx val = (col < n1_len) ? src[base + r * n1_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * N2 + r, val);
    }
    __syncthreads();

    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    bool inv = (p.inverse != 0u);
    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);

    for (unsigned int c = wid; c < TILE_T; c += WAVES) {
        unsigned int col = k0 + c;
        if (col < n1_len) {
            Cplx v[E2];
            #pragma unroll
            for (unsigned int e = 0u; e < E2; ++e) {
                v[e] = lds_load(smem_raw, p_cap, c * N2 + lane * E2 + e);
            }
            wave32_fft_pow2<N2>(v, inv);
            #pragma unroll
            for (unsigned int k_hi = 0u; k_hi < E2; ++k_hi) {
                unsigned int k2 = k_hi * 32u + lane;
                Cplx val = do_scale ? c_scale(v[k_hi], s) : v[k_hi];
                lds_store(smem_raw, p_cap, c * N2 + k2, val);
            }
        }
    }
    __syncthreads();

    for (unsigned int idx = tid; idx < N2 * TILE_T; idx += BLK_X) {
        unsigned int r = idx / TILE_T;
        unsigned int c = idx & (TILE_T - 1u);
        unsigned int col = k0 + c;
        if (col < n1_len) {
            dst[base + r * n1_len + col] = lds_load(smem_raw, p_cap, c * N2 + r);
        }
    }
}

#ifdef FURRIER_IS_F32
extern "C" __global__ void fft_fs_p1_64(const Cplx* src, Cplx* dst, const Cplx* tw, FourStepPassParams p) {
    fft_fs_pass1_impl<64u, 32u, 256u>(src, dst, tw, p);
}
extern "C" __global__ void fft_fs_p1_128(const Cplx* src, Cplx* dst, const Cplx* tw, FourStepPassParams p) {
    fft_fs_pass1_impl<128u, 16u, 256u>(src, dst, tw, p);
}
extern "C" __global__ void fft_fs_p1_256(const Cplx* src, Cplx* dst, const Cplx* tw, FourStepPassParams p) {
    fft_fs_pass1_impl<256u, 8u, 256u>(src, dst, tw, p);
}
extern "C" __global__ void fft_fs_p2_64(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    fft_fs_pass2_impl<64u, 32u, 256u>(src, dst, p);
}
extern "C" __global__ void fft_fs_p2_128(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    fft_fs_pass2_impl<128u, 16u, 256u>(src, dst, p);
}
extern "C" __global__ void fft_fs_p2_256(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    fft_fs_pass2_impl<256u, 8u, 256u>(src, dst, p);
}
#else
// 16.9 KiB LDS per block (3 WGs/CU = 3x occupancy on RDNA 4 64 KiB LDS for 16B ds/f64!)
extern "C" __global__ void fft_fs_p1_64(const Cplx* src, Cplx* dst, const Cplx* tw, FourStepPassParams p) {
    fft_fs_pass1_impl<64u, 16u, 256u>(src, dst, tw, p);
}
extern "C" __global__ void fft_fs_p1_128(const Cplx* src, Cplx* dst, const Cplx* tw, FourStepPassParams p) {
    fft_fs_pass1_impl<128u, 8u, 256u>(src, dst, tw, p);
}
extern "C" __global__ void fft_fs_p1_256(const Cplx* src, Cplx* dst, const Cplx* tw, FourStepPassParams p) {
    fft_fs_pass1_impl<256u, 4u, 128u>(src, dst, tw, p);
}
extern "C" __global__ void fft_fs_p2_64(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    fft_fs_pass2_impl<64u, 16u, 256u>(src, dst, p);
}
extern "C" __global__ void fft_fs_p2_128(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    fft_fs_pass2_impl<128u, 8u, 256u>(src, dst, p);
}
extern "C" __global__ void fft_fs_p2_256(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    fft_fs_pass2_impl<256u, 4u, 128u>(src, dst, p);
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
__device__ __forceinline__ float2 f16_tw256(unsigned int k, bool inv) {
    k &= 255u;
    float2 z = (k < 128u) ? TW256_TBL[k] : f16_c_neg(TW256_TBL[k - 128u]);
    return inv ? f16_c_conj(z) : z;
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

__device__ __forceinline__ float2 f16_w32_fft16(float2 x, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int l16 = lane & 15u;
    unsigned int base16 = lane & 16u;
    { float2 o = f16_shfl_xor(x, 8); bool hi = (l16 & 8u) != 0u; x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); if ((l16 & 12u) == 12u) { x = inv ? f16_c_mul_i(x) : f16_c_mul_neg_i(x); } }
    { float2 o = f16_shfl_xor(x, 4); bool hi = (l16 & 4u) != 0u; x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); }
    { unsigned int k1 = ((l16 >> 3) & 1u) | ((l16 >> 1) & 2u); x = f16_c_mul(x, f16_tw256((k1 * (l16 & 3u)) << 4, inv)); }
    { float2 o = f16_shfl_xor(x, 2); bool hi = (l16 & 2u) != 0u; x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); if ((l16 & 3u) == 3u) { x = inv ? f16_c_mul_i(x) : f16_c_mul_neg_i(x); } }
    { float2 o = f16_shfl_xor(x, 1); bool hi = (l16 & 1u) != 0u; x = f16_c_add(hi ? o : x, hi ? make_float2(-x.x, -x.y) : o); }
    unsigned int rev4 = ((l16 & 1u) << 3) | ((l16 & 2u) << 1) | ((l16 & 4u) >> 1) | ((l16 & 8u) >> 3);
    return f16_shfl(x, (int)(base16 | rev4));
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

template<unsigned int M>
__device__ __forceinline__ void f16_w32_fft_pow2(float2* v, bool inv);

template<>
__device__ __forceinline__ void f16_w32_fft_pow2<32u>(float2* v, bool inv) {
    v[0] = f16_w32_fft32(v[0], inv);
}
template<>
__device__ __forceinline__ void f16_w32_fft_pow2<64u>(float2* v, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    v[0] = f16_w32_fft32(v[0], inv);
    v[1] = f16_w32_fft32(v[1], inv);
    v[1] = f16_c_mul(v[1], f16_tw256(lane << 2, inv));
    float2 o[2]; f16_bfly2(v[0], v[1], o);
    v[0] = o[0]; v[1] = o[1];
}
template<>
__device__ __forceinline__ void f16_w32_fft_pow2<128u>(float2* v, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    v[0] = f16_w32_fft32(v[0], inv);
    v[1] = f16_w32_fft32(v[1], inv);
    v[2] = f16_w32_fft32(v[2], inv);
    v[3] = f16_w32_fft32(v[3], inv);
    v[1] = f16_c_mul(v[1], f16_tw256(lane << 1, inv));
    v[2] = f16_c_mul(v[2], f16_tw256(lane << 2, inv));
    v[3] = f16_c_mul(v[3], f16_tw256((3u * lane) << 1, inv));
    float2 o[4]; f16_bfly4(v[0], v[1], v[2], v[3], inv, o);
    v[0] = o[0]; v[1] = o[1]; v[2] = o[2]; v[3] = o[3];
}
template<>
__device__ __forceinline__ void f16_w32_fft_pow2<256u>(float2* v, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = f16_w32_fft32(v[e], inv); }
    #pragma unroll
    for (unsigned int e = 1u; e < 8u; ++e) { v[e] = f16_c_mul(v[e], f16_tw256(e * lane, inv)); }
    float2 o[8]; f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, o);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = o[e]; }
}

extern "C" __global__ void fft_f16_w32_32(unsigned int* data, Wave32FftParams p) {
    unsigned int wid = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    if (bid >= p.batch) { return; }
    unsigned int idx = bid * 32u + lane;
    float2 x = f16_w32_fft32(h2_unpack(data[idx]), p.inverse != 0u);
    data[idx] = h2_pack(f16_c_scale(x, p.scale_hi));
}

template<unsigned int N_LEN>
__device__ __forceinline__ void fft_f16_small_impl(unsigned int* data, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    constexpr unsigned int E = N_LEN / 32u;
    unsigned int wid = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    unsigned int w_off = wid * N_LEN;

    if (bid < p.batch) {
        unsigned int base = bid * N_LEN;
        #pragma unroll
        for (unsigned int e = 0u; e < E; ++e) {
            unsigned int pos = e * 32u + lane;
            smem[pad32(w_off + pos)] = data[base + pos];
        }
    }
    __syncthreads();

    if (bid < p.batch) {
        float2 v[E];
        #pragma unroll
        for (unsigned int e = 0u; e < E; ++e) {
            v[e] = f16_lds_load(smem, w_off + lane * E + e);
        }
        f16_w32_fft_pow2<N_LEN>(v, p.inverse != 0u);
        unsigned int base = bid * N_LEN;
        #pragma unroll
        for (unsigned int k_hi = 0u; k_hi < E; ++k_hi) {
            data[base + k_hi * 32u + lane] = h2_pack(f16_c_scale(v[k_hi], p.scale_hi));
        }
    }
}

extern "C" __global__ void fft_f16_w32_64(unsigned int* data, Wave32FftParams p) { fft_f16_small_impl<64u>(data, p); }
extern "C" __global__ void fft_f16_w32_128(unsigned int* data, Wave32FftParams p) { fft_f16_small_impl<128u>(data, p); }
extern "C" __global__ void fft_f16_w32_256(unsigned int* data, Wave32FftParams p) { fft_f16_small_impl<256u>(data, p); }

// Single-pass 1x pad32 LDS FP16 FFT up to N = 8192 (128 x 64 = 33 KiB LDS!), FP32 compute!
template<unsigned int N1, unsigned int N2>
__device__ __forceinline__ void fft_f16_lds_impl(
    unsigned int* data, const float2* twiddles, Wave32FftParams p)
{
    extern __shared__ unsigned int smem[];
    constexpr unsigned int N_LEN = N1 * N2;
    constexpr unsigned int E2 = N2 / 32u;
    constexpr unsigned int ROWS_PER_WAVE = N1 / 8u;
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int base = bid * N_LEN;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < N_LEN; i += 256u) {
        smem[pad32(i)] = data[base + i];
    }
    __syncthreads();

    // Pass 1: N2 column FFTs of length N1 in FP32 + FP32 twiddle multiply
    if constexpr (N1 == 16u) {
        unsigned int hid = tid >> 4;
        unsigned int l16 = tid & 15u;
        for (unsigned int n2 = hid; n2 < N2; n2 += 16u) {
            float2 x = f16_lds_load(smem, l16 * N2 + n2);
            x = f16_w32_fft16(x, inv);
            float2 w = twiddles[l16 * N2 + n2];
            if (inv) { w = f16_c_conj(w); }
            f16_lds_store(smem, l16 * N2 + n2, f16_c_mul(x, w));
        }
    } else {
        constexpr unsigned int E1 = N1 / 32u;
        for (unsigned int n2 = wid; n2 < N2; n2 += 8u) {
            float2 v[E1];
            #pragma unroll
            for (unsigned int e = 0u; e < E1; ++e) {
                v[e] = f16_lds_load(smem, (lane * E1 + e) * N2 + n2);
            }
            f16_w32_fft_pow2<N1>(v, inv);
            #pragma unroll
            for (unsigned int k_hi = 0u; k_hi < E1; ++k_hi) {
                unsigned int k1 = k_hi * 32u + lane;
                float2 w = twiddles[k1 * N2 + n2];
                if (inv) { w = f16_c_conj(w); }
                f16_lds_store(smem, k1 * N2 + n2, f16_c_mul(v[k_hi], w));
            }
        }
    }
    __syncthreads();

    // Pass 2: N1 row FFTs of length N2 in FP32, packed to half2 in VGPRs across barrier
    unsigned int packed_regs[ROWS_PER_WAVE * E2];
    float scale = p.scale_hi;
    #pragma unroll
    for (unsigned int r_idx = 0u; r_idx < ROWS_PER_WAVE; ++r_idx) {
        unsigned int k1 = wid + r_idx * 8u;
        float2 v[E2];
        #pragma unroll
        for (unsigned int e = 0u; e < E2; ++e) {
            v[e] = f16_lds_load(smem, k1 * N2 + lane * E2 + e);
        }
        f16_w32_fft_pow2<N2>(v, inv);
        #pragma unroll
        for (unsigned int k_hi = 0u; k_hi < E2; ++k_hi) {
            packed_regs[r_idx * E2 + k_hi] = h2_pack(f16_c_scale(v[k_hi], scale));
        }
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int r_idx = 0u; r_idx < ROWS_PER_WAVE; ++r_idx) {
        unsigned int k1 = wid + r_idx * 8u;
        #pragma unroll
        for (unsigned int k_hi = 0u; k_hi < E2; ++k_hi) {
            unsigned int k2 = k_hi * 32u + lane;
            smem[pad32(k2 * N1 + k1)] = packed_regs[r_idx * E2 + k_hi];
        }
    }
    __syncthreads();

    for (unsigned int i = tid; i < N_LEN; i += 256u) {
        data[base + i] = smem[pad32(i)];
    }
}

extern "C" __global__ void fft_f16_w32_512(unsigned int* d, const float2* tw, Wave32FftParams p) { fft_f16_lds_impl<16u, 32u>(d, tw, p); }
extern "C" __global__ void fft_f16_w32_1024(unsigned int* d, const float2* tw, Wave32FftParams p) { fft_f16_lds_impl<32u, 32u>(d, tw, p); }
extern "C" __global__ void fft_f16_w32_2048(unsigned int* d, const float2* tw, Wave32FftParams p) { fft_f16_lds_impl<64u, 32u>(d, tw, p); }
extern "C" __global__ void fft_f16_w32_4096(unsigned int* d, const float2* tw, Wave32FftParams p) { fft_f16_lds_impl<64u, 64u>(d, tw, p); }
extern "C" __global__ void fft_f16_w32_8192(unsigned int* d, const float2* tw, Wave32FftParams p) { fft_f16_lds_impl<128u, 64u>(d, tw, p); }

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
    let tw = gen_tw256_table_f32();
    format!("{COMMON_PARAMS_HIP}\n{tw}\n{PREAMBLE_F32}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for ~48-bit `ds_float2` (`-ffp-contract=off`) FFT and DSP kernels.
pub(crate) fn source_ds() -> String {
    let tw = gen_tw256_table_ds();
    format!("{DS_FLOAT2_HIP_HEADER}\n{COMMON_PARAMS_HIP}\n{tw}\n{PREAMBLE_DS}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for native IEEE-754 `FP64` (CDNA) FFT and DSP kernels.
pub(crate) fn source_f64() -> String {
    let tw = gen_tw256_table_f64();
    format!("{COMMON_PARAMS_HIP}\n{tw}\n{PREAMBLE_F64}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for `FP16` (`_Float16` packed `half2`) FFT kernels with `FP32` compute.
pub(crate) fn source_f16() -> String {
    let tw = gen_tw256_table_f32();
    format!("{COMMON_PARAMS_HIP}\n{tw}\n{KERNELS_F16_HIP}")
}
