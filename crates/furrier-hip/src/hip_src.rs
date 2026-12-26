//! Embedded HIP C++ compute kernel sources for `furrier-hip` (`FP32`, ~48-bit `ds_float2`,
//! and native `FP64` for CDNA GPUs).
//!
//! Compiled lazily at runtime via `cauldrun-hip` (`hiprtc`) targeting the detected `gfxXXXX`
//! architecture and cached in-memory and on-disk via SHA-256 HSACO keys. Zero build-time
//! `hipcc` or ROCm C++ SDK headers are required.
#![forbid(unsafe_code)]

use cauldrun_hip::DS_FLOAT2_HIP_HEADER;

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
"#;

const PREAMBLE_F32: &str = r#"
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
"#;

const PREAMBLE_DS: &str = r#"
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
"#;

const PREAMBLE_F64: &str = r#"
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
"#;

const KERNELS_BODY_HIP: &str = r#"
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

// ---- Single-pass 64 KiB LDS mixed-radix (radix-8/4/2/3/5/7) batched 1D FFT ----
extern "C" __global__ void fft_lds_mixed(
    Cplx* data,
    const Cplx* twiddles,
    LdsMixedParams p)
{
    extern __shared__ unsigned char smem_raw[];
    Cplx* sbuf = reinterpret_cast<Cplx*>(smem_raw);

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    unsigned int n = p.n;
    unsigned int base = bid * n;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < n; i += tgs) {
        sbuf[i] = data[base + i];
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
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    c_mul(sbuf[sbase + 4u * q], w4),
                    c_mul(sbuf[sbase + 5u * q], w5),
                    c_mul(sbuf[sbase + 6u * q], w6),
                    c_mul(sbuf[sbase + 7u * q], w7),
                    inv, out);
                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
                sbuf[dbase + 5u * mq] = out[5];
                sbuf[dbase + 6u * mq] = out[6];
                sbuf[dbase + 7u * mq] = out[7];
            } else if (r == 4u) {
                unsigned int tw_i = tw_off + 3u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); }
                Cplx out[4];
                bfly4(
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    inv, out);
                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
            } else if (r == 2u) {
                Cplx w1 = twiddles[tw_off + j];
                if (inv) { w1 = c_conj(w1); }
                Cplx out[2];
                bfly2(sbuf[sbase], c_mul(sbuf[sbase + q], w1), out);
                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
            } else if (r == 3u) {
                unsigned int tw_i = tw_off + 2u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); }
                Cplx out[3];
                bfly3(sbuf[sbase], c_mul(sbuf[sbase + q], w1), c_mul(sbuf[sbase + 2u * q], w2), inv, out);
                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
            } else if (r == 5u) {
                unsigned int tw_i = tw_off + 4u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4); }
                Cplx out[5];
                bfly5(
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    c_mul(sbuf[sbase + 4u * q], w4),
                    inv, out);
                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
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
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    c_mul(sbuf[sbase + 4u * q], w4),
                    c_mul(sbuf[sbase + 5u * q], w5),
                    c_mul(sbuf[sbase + 6u * q], w6),
                    inv, out);
                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
                sbuf[dbase + 5u * mq] = out[5];
                sbuf[dbase + 6u * mq] = out[6];
            }
        }

        __syncthreads();
        unsigned int tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    for (unsigned int i = tid; i < n; i += tgs) {
        data[base + i] = c_scale(sbuf[src_off + i], s);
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

// ---- Scale/Copy, Four-Step Twiddle, Bank-Conflict-Free 16x16 LDS Transpose ----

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

extern "C" __global__ void transpose_2d(const Cplx* src, Cplx* dst, TransposeParams p) {
    __shared__ Cplx tile[16][17];
    unsigned int b = blockIdx.z;
    if (b >= p.batch) { return; }
    unsigned int mat_off = b * p.rows * p.cols;
    unsigned int c = blockIdx.x * 16u + threadIdx.x;
    unsigned int r = blockIdx.y * 16u + threadIdx.y;
    if (r < p.rows && c < p.cols) {
        tile[threadIdx.y][threadIdx.x] = src[mat_off + r * p.cols + c];
    }
    __syncthreads();
    unsigned int out_r = blockIdx.x * 16u + threadIdx.y;
    unsigned int out_c = blockIdx.y * 16u + threadIdx.x;
    if (out_r < p.cols && out_c < p.rows) {
        dst[mat_off + out_r * p.rows + out_c] = tile[threadIdx.x][threadIdx.y];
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

// ---- Fused RFFT / IRFFT kernels ----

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

// ---- Spectral / DSP / Convolution / Welch / STFT / NUFFT GPU kernels ----

extern "C" __global__ void convolve_pointwise_mul(
    Cplx* data, const Cplx* kernel_spec, PointwiseMulParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int k = gid % p.spec_len;
    data[gid] = c_mul(data[gid], kernel_spec[k]);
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

    // Optional constant or linear detrending computed per frame in LDS (small seg_len).
    __shared__ double s_mean;
    __shared__ double s_slope;
    if (p.detrend_mode != 0u && tid == 0u) {
        double sum_y = 0.0;
        double sum_iy = 0.0;
        double n_d = (double)p.seg_len;
        for (unsigned int i = 0u; i < p.seg_len; ++i) {
            long long idx = base_i + (long long)i;
            double v = (idx >= 0 && (unsigned long long)idx < (unsigned long long)p.sig_len)
                ? r_to_f64(signal[(unsigned int)idx])
                : 0.0;
            sum_y += v;
            sum_iy += (double)i * v;
        }
        double mean = sum_y / n_d;
        s_mean = mean;
        if (p.detrend_mode == 2u && p.seg_len > 1u) {
            double xm = 0.5 * (n_d - 1.0);
            double var = n_d * (n_d * n_d - 1.0) / 12.0;
            s_slope = (sum_iy - n_d * xm * mean) / var;
        } else {
            s_slope = 0.0;
        }
    }
    __syncthreads();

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
    // Map x in [-pi, pi) or arbitrary real to [0, n_grid)
    double u = x * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;
    double inv_hw = 2.0 / (double)p.width;
    Cplx acc = c_zero();
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        if (arg > 0.0) {
            double w = exp(p.beta * (sqrt(arg) - 1.0));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            acc = c_add(acc, c_scale(grid[(unsigned int)wrapped], r_from_f64(w)));
        }
    }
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
    double inv_hw = 2.0 / (double)p.width;

    double w1_arr[16];
    double w2_arr[16];
    int idx1_arr[16];
    int idx2_arr[16];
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

    Cplx acc = c_zero();
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int row_off = (unsigned int)idx1_arr[t1] * p.g2;
        Cplx row_acc = c_zero();
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            row_acc = c_add(row_acc, c_scale(grid[row_off + (unsigned int)idx2_arr[t2]], r_from_f64(w2)));
        }
        acc = c_add(acc, c_scale(row_acc, r_from_f64(w1)));
    }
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
    double inv_hw = 2.0 / (double)p.width;

    double w1_arr[16];
    double w2_arr[16];
    double w3_arr[16];
    int idx1_arr[16];
    int idx2_arr[16];
    int idx3_arr[16];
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

    Cplx acc = c_zero();
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int plane_off = (unsigned int)idx1_arr[t1] * p.g2;
        Cplx plane_acc = c_zero();
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int row_off = (plane_off + (unsigned int)idx2_arr[t2]) * p.g3;
            Cplx row_acc = c_zero();
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                double w3 = w3_arr[t3];
                if (w3 == 0.0) { continue; }
                row_acc = c_add(row_acc, c_scale(grid[row_off + (unsigned int)idx3_arr[t3]], r_from_f64(w3)));
            }
            plane_acc = c_add(plane_acc, c_scale(row_acc, r_from_f64(w2)));
        }
        acc = c_add(acc, c_scale(plane_acc, r_from_f64(w1)));
    }
    out[j] = acc;
}

extern "C" __global__ void apft_inverse_batch(
    const RealT* synth,
    const Cplx* spec_in,
    RealT* time_out,
    ApftBatchParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_samples) { return; }
    unsigned int b = gid / p.num_samples;
    unsigned int n = gid - b * p.num_samples;
    unsigned int row_off = n * p.num_dof;
    unsigned int spec_off = b * p.num_tones;

    RealT acc = r_mul(synth[row_off], c_re(spec_in[spec_off]));
    for (unsigned int k = 1u; k < p.num_tones; ++k) {
        Cplx ck = spec_in[spec_off + k];
        acc = r_add(acc, r_mul(synth[row_off + 2u * k - 1u], c_re(ck)));
        acc = r_add(acc, r_mul(synth[row_off + 2u * k], c_im(ck)));
    }
    time_out[gid] = acc;
}

extern "C" __global__ void apft_forward_batch(
    const RealT* analysis,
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
            acc = r_add(acc, r_mul(analysis[n], time_in[time_off + n]));
        }
        spec_out[gid] = c_make(acc, r_zero());
    } else {
        unsigned int re_row = (2u * k - 1u) * p.num_samples;
        unsigned int im_row = (2u * k) * p.num_samples;
        RealT acc_re = r_zero();
        RealT acc_im = r_zero();
        for (unsigned int n = 0u; n < p.num_samples; ++n) {
            RealT xn = time_in[time_off + n];
            acc_re = r_add(acc_re, r_mul(analysis[re_row + n], xn));
            acc_im = r_add(acc_im, r_mul(analysis[im_row + n], xn));
        }
        spec_out[gid] = c_make(acc_re, acc_im);
    }
}
"#;

/// Full HIP C++ source module for native `FP32` FFT and DSP kernels.
pub(crate) fn source_f32() -> String {
    format!("{COMMON_PARAMS_HIP}\n{PREAMBLE_F32}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for ~48-bit `ds_float2` (`-ffp-contract=off`) FFT and DSP kernels.
pub(crate) fn source_ds() -> String {
    format!("{DS_FLOAT2_HIP_HEADER}\n{COMMON_PARAMS_HIP}\n{PREAMBLE_DS}\n{KERNELS_BODY_HIP}")
}

/// Full HIP C++ source module for native IEEE-754 `FP64` (CDNA) FFT and DSP kernels.
pub(crate) fn source_f64() -> String {
    format!("{COMMON_PARAMS_HIP}\n{PREAMBLE_F64}\n{KERNELS_BODY_HIP}")
}
