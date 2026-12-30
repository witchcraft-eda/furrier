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

#ifdef FURRIER_GFX12
__device__ __forceinline__ float2 f16_dpp_xor1(float2 v)  { return make_float2(dpp_xor1_f32(v.x),  dpp_xor1_f32(v.y)); }
__device__ __forceinline__ float2 f16_dpp_xor2(float2 v)  { return make_float2(dpp_xor2_f32(v.x),  dpp_xor2_f32(v.y)); }
__device__ __forceinline__ float2 f16_dpp_xor4(float2 v)  { return make_float2(dpp_xor4_f32(v.x),  dpp_xor4_f32(v.y)); }
__device__ __forceinline__ float2 f16_dpp_xor8(float2 v)  { return make_float2(dpp_xor8_f32(v.x),  dpp_xor8_f32(v.y)); }
__device__ __forceinline__ float2 f16_dpp_xor16(float2 v) { return make_float2(dpp_xor16_f32(v.x), dpp_xor16_f32(v.y)); }
__device__ __forceinline__ float2 f16_dpp_rev5(float2 v, unsigned int lane) {
    return make_float2(dpp_rev5_f32(v.x, lane), dpp_rev5_f32(v.y, lane));
}
__device__ __forceinline__ void f16_dpp_transpose_8x8(float2* v, unsigned int lt) {
    bool h0 = (lt & 1u) != 0u;
    #pragma unroll
    for (unsigned int i = 0u; i < 8u; i += 2u) {
        float2 s = h0 ? v[i] : v[i + 1u];
        float2 r = f16_dpp_xor1(s);
        v[i]      = h0 ? r : v[i];
        v[i + 1u] = h0 ? v[i + 1u] : r;
    }
    bool h1 = (lt & 2u) != 0u;
    #pragma unroll
    for (unsigned int g = 0u; g < 8u; g += 4u) {
        #pragma unroll
        for (unsigned int k = 0u; k < 2u; ++k) {
            unsigned int i = g + k;
            float2 s = h1 ? v[i] : v[i + 2u];
            float2 r = f16_dpp_xor2(s);
            v[i]      = h1 ? r : v[i];
            v[i + 2u] = h1 ? v[i + 2u] : r;
        }
    }
    bool h2 = (lt & 4u) != 0u;
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        float2 s = h2 ? v[k] : v[k + 4u];
        float2 r = f16_dpp_xor4(s);
        v[k]      = h2 ? r : v[k];
        v[k + 4u] = h2 ? v[k + 4u] : r;
    }
}
__device__ __forceinline__ void f16_dpp_transpose_16x16(float2* v, unsigned int lt) {
    bool h0 = (lt & 1u) != 0u;
    #pragma unroll
    for (unsigned int i = 0u; i < 16u; i += 2u) {
        float2 s = h0 ? v[i] : v[i + 1u];
        float2 r = f16_dpp_xor1(s);
        v[i]      = h0 ? r : v[i];
        v[i + 1u] = h0 ? v[i + 1u] : r;
    }
    bool h1 = (lt & 2u) != 0u;
    #pragma unroll
    for (unsigned int g = 0u; g < 16u; g += 4u) {
        #pragma unroll
        for (unsigned int k = 0u; k < 2u; ++k) {
            unsigned int i = g + k;
            float2 s = h1 ? v[i] : v[i + 2u];
            float2 r = f16_dpp_xor2(s);
            v[i]      = h1 ? r : v[i];
            v[i + 2u] = h1 ? v[i + 2u] : r;
        }
    }
    bool h2 = (lt & 4u) != 0u;
    #pragma unroll
    for (unsigned int g = 0u; g < 16u; g += 8u) {
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            unsigned int i = g + k;
            float2 s = h2 ? v[i] : v[i + 4u];
            float2 r = f16_dpp_xor4(s);
            v[i]      = h2 ? r : v[i];
            v[i + 4u] = h2 ? v[i + 4u] : r;
        }
    }
    bool h3 = (lt & 8u) != 0u;
    #pragma unroll
    for (unsigned int k = 0u; k < 8u; ++k) {
        float2 s = h3 ? v[k] : v[k + 8u];
        float2 r = f16_dpp_xor8(s);
        v[k]      = h3 ? r : v[k];
        v[k + 8u] = h3 ? v[k + 8u] : r;
    }
}
__device__ __forceinline__ void f16_apply_tw16_recurrence(float2* v, float2 w1) {
    float2 w2 = f16_c_mul(w1, w1);
    float2 w3 = f16_c_mul(w2, w1);
    float2 w4 = f16_c_mul(w2, w2);
    float2 w8 = f16_c_mul(w4, w4);
    float2 w12 = f16_c_mul(w8, w4);
    v[1]  = f16_c_mul(v[1],  w1);
    v[2]  = f16_c_mul(v[2],  w2);
    v[3]  = f16_c_mul(v[3],  w3);
    v[4]  = f16_c_mul(v[4],  w4);
    v[5]  = f16_c_mul(v[5],  f16_c_mul(w4, w1));
    v[6]  = f16_c_mul(v[6],  f16_c_mul(w4, w2));
    v[7]  = f16_c_mul(v[7],  f16_c_mul(w4, w3));
    v[8]  = f16_c_mul(v[8],  w8);
    v[9]  = f16_c_mul(v[9],  f16_c_mul(w8, w1));
    v[10] = f16_c_mul(v[10], f16_c_mul(w8, w2));
    v[11] = f16_c_mul(v[11], f16_c_mul(w8, w3));
    v[12] = f16_c_mul(v[12], w12);
    v[13] = f16_c_mul(v[13], f16_c_mul(w12, w1));
    v[14] = f16_c_mul(v[14], f16_c_mul(w12, w2));
    v[15] = f16_c_mul(v[15], f16_c_mul(w12, w3));
}
__device__ __forceinline__ void f16_fft64_dpp_8x8(float2* v, unsigned int lt, bool inv) {
    f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    f16_dpp_transpose_8x8(v, lt);
    float2 w1 = f16_tw512(lt << 3, inv);
    float2 w2 = f16_c_mul(w1, w1);
    float2 w3 = f16_c_mul(w2, w1);
    float2 w4 = f16_c_mul(w2, w2);
    v[1] = f16_c_mul(v[1], w1);
    v[2] = f16_c_mul(v[2], w2);
    v[3] = f16_c_mul(v[3], w3);
    v[4] = f16_c_mul(v[4], w4);
    v[5] = f16_c_mul(v[5], f16_c_mul(w4, w1));
    v[6] = f16_c_mul(v[6], f16_c_mul(w4, w2));
    v[7] = f16_c_mul(v[7], f16_c_mul(w4, w3));
    f16_bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
}
__device__ __forceinline__ void f16_fft128_dpp_16x8(float2* v, unsigned int lt, bool inv) {
    f16_bfly16(v, inv);
    f16_dpp_transpose_8x8(&v[0], lt);
    f16_dpp_transpose_8x8(&v[8], lt);
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 8u + lt;
        float2* vp = &v[u * 8u];
        float2 w1 = f16_tw512(j << 2, inv);
        float2 w2 = f16_c_mul(w1, w1);
        float2 w3 = f16_c_mul(w2, w1);
        float2 w4 = f16_c_mul(w2, w2);
        vp[1] = f16_c_mul(vp[1], w1);
        vp[2] = f16_c_mul(vp[2], w2);
        vp[3] = f16_c_mul(vp[3], w3);
        vp[4] = f16_c_mul(vp[4], w4);
        vp[5] = f16_c_mul(vp[5], f16_c_mul(w4, w1));
        vp[6] = f16_c_mul(vp[6], f16_c_mul(w4, w2));
        vp[7] = f16_c_mul(vp[7], f16_c_mul(w4, w3));
        f16_bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
}
__device__ __forceinline__ void f16_fft256_dpp_16x16(float2* v, unsigned int lt, bool inv) {
    f16_bfly16(v, inv);
    f16_dpp_transpose_16x16(v, lt);
    f16_apply_tw16_recurrence(v, f16_tw512(lt << 1, inv));
    f16_bfly16(v, inv);
}
#endif

__device__ __forceinline__ float2 f16_c_select(bool cond, float2 a, float2 b) {
    return make_float2(cond ? a.x : b.x, cond ? a.y : b.y);
}
__device__ __forceinline__ void f16_w32_twiddles(unsigned int lane, bool inv, float2* out_w32, float2* out_w8) {
    unsigned int k1 = ((lane >> 4) & 1u) | ((lane >> 2) & 2u);
    unsigned int n2 = lane & 7u;
    *out_w32 = f16_tw256((k1 * n2) << 3, inv);
    unsigned int r8_k = ((lane & 4u) != 0u) ? (lane & 3u) : 0u;
    *out_w8 = f16_tw256(r8_k << 5, inv);
}

// 2x-ILP branchless wave32 FFT-32 pair for FP16 kernels (ZERO s_cbranch_execz, ZERO ds_bpermute on gfx12!)
__device__ __forceinline__ void f16_w32_fft32_x2(float2* pa, float2* pb, float2 w32, float2 w8, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    bool h16 = (lane & 16u) != 0u;
    bool r24 = (lane & 24u) == 24u;
    bool h8  = (lane & 8u) != 0u;
    bool h4  = (lane & 4u) != 0u;
    bool h2  = (lane & 2u) != 0u;
    bool r3  = (lane & 3u) == 3u;
    bool h1  = (lane & 1u) != 0u;
    float2 a = *pa;
    float2 b = *pb;
#ifdef FURRIER_GFX12
    { float2 oa = f16_dpp_xor16(a), ob = f16_dpp_xor16(b);
      a = f16_c_add(f16_c_select(h16, oa, a), f16_c_select(h16, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h16, ob, b), f16_c_select(h16, make_float2(-b.x, -b.y), ob));
      a = f16_c_select(r24, inv ? f16_c_mul_i(a) : f16_c_mul_neg_i(a), a);
      b = f16_c_select(r24, inv ? f16_c_mul_i(b) : f16_c_mul_neg_i(b), b); }
    { float2 oa = f16_dpp_xor8(a), ob = f16_dpp_xor8(b);
      a = f16_c_add(f16_c_select(h8, oa, a), f16_c_select(h8, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h8, ob, b), f16_c_select(h8, make_float2(-b.x, -b.y), ob)); }
    a = f16_c_mul(a, w32);
    b = f16_c_mul(b, w32);
    { float2 oa = f16_dpp_xor4(a), ob = f16_dpp_xor4(b);
      a = f16_c_add(f16_c_select(h4, oa, a), f16_c_select(h4, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h4, ob, b), f16_c_select(h4, make_float2(-b.x, -b.y), ob));
      a = f16_c_mul(a, w8);
      b = f16_c_mul(b, w8); }
    { float2 oa = f16_dpp_xor2(a), ob = f16_dpp_xor2(b);
      a = f16_c_add(f16_c_select(h2, oa, a), f16_c_select(h2, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h2, ob, b), f16_c_select(h2, make_float2(-b.x, -b.y), ob));
      a = f16_c_select(r3, inv ? f16_c_mul_i(a) : f16_c_mul_neg_i(a), a);
      b = f16_c_select(r3, inv ? f16_c_mul_i(b) : f16_c_mul_neg_i(b), b); }
    { float2 oa = f16_dpp_xor1(a), ob = f16_dpp_xor1(b);
      a = f16_c_add(f16_c_select(h1, oa, a), f16_c_select(h1, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h1, ob, b), f16_c_select(h1, make_float2(-b.x, -b.y), ob)); }
    *pa = f16_dpp_rev5(a, lane);
    *pb = f16_dpp_rev5(b, lane);
#else
    { float2 oa = f16_shfl_xor(a, 16), ob = f16_shfl_xor(b, 16);
      a = f16_c_add(f16_c_select(h16, oa, a), f16_c_select(h16, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h16, ob, b), f16_c_select(h16, make_float2(-b.x, -b.y), ob));
      a = f16_c_select(r24, inv ? f16_c_mul_i(a) : f16_c_mul_neg_i(a), a);
      b = f16_c_select(r24, inv ? f16_c_mul_i(b) : f16_c_mul_neg_i(b), b); }
    { float2 oa = f16_shfl_xor(a, 8), ob = f16_shfl_xor(b, 8);
      a = f16_c_add(f16_c_select(h8, oa, a), f16_c_select(h8, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h8, ob, b), f16_c_select(h8, make_float2(-b.x, -b.y), ob)); }
    a = f16_c_mul(a, w32);
    b = f16_c_mul(b, w32);
    { float2 oa = f16_shfl_xor(a, 4), ob = f16_shfl_xor(b, 4);
      a = f16_c_add(f16_c_select(h4, oa, a), f16_c_select(h4, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h4, ob, b), f16_c_select(h4, make_float2(-b.x, -b.y), ob));
      a = f16_c_mul(a, w8);
      b = f16_c_mul(b, w8); }
    { float2 oa = f16_shfl_xor(a, 2), ob = f16_shfl_xor(b, 2);
      a = f16_c_add(f16_c_select(h2, oa, a), f16_c_select(h2, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h2, ob, b), f16_c_select(h2, make_float2(-b.x, -b.y), ob));
      a = f16_c_select(r3, inv ? f16_c_mul_i(a) : f16_c_mul_neg_i(a), a);
      b = f16_c_select(r3, inv ? f16_c_mul_i(b) : f16_c_mul_neg_i(b), b); }
    { float2 oa = f16_shfl_xor(a, 1), ob = f16_shfl_xor(b, 1);
      a = f16_c_add(f16_c_select(h1, oa, a), f16_c_select(h1, make_float2(-a.x, -a.y), oa));
      b = f16_c_add(f16_c_select(h1, ob, b), f16_c_select(h1, make_float2(-b.x, -b.y), ob)); }
    unsigned int rev5 = ((lane & 1u) << 4) | ((lane & 2u) << 2) | (lane & 4u) | ((lane & 8u) >> 2) | ((lane & 16u) >> 4);
    *pa = f16_shfl(a, (int)rev5);
    *pb = f16_shfl(b, (int)rev5);
#endif
}

__device__ __forceinline__ float2 f16_w32_fft32(float2 x, bool inv) {
    float2 w32, w8;
    f16_w32_twiddles(threadIdx.x & 31u, inv, &w32, &w8);
    float2 dummy = make_float2(0.0f, 0.0f);
    f16_w32_fft32_x2(&x, &dummy, w32, w8, inv);
    return x;
}

extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_32(unsigned int* data, Wave32FftParams p) {
    unsigned int wid = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    bool inv = (p.inverse != 0u);
    float s = p.scale_hi;
#ifdef FURRIER_GFX12
    unsigned int bid0 = (blockIdx.x * 8u + wid) * 2u;
    if (bid0 >= p.batch) { return; }
    unsigned int bid1 = bid0 + 1u;
    float2 w32, w8;
    f16_w32_twiddles(lane, inv, &w32, &w8);
    float2 a = h2_unpack(data[bid0 * 32u + lane]);
    float2 b = (bid1 < p.batch) ? h2_unpack(data[bid1 * 32u + lane]) : make_float2(0.0f, 0.0f);
    f16_w32_fft32_x2(&a, &b, w32, w8, inv);
    data[bid0 * 32u + lane] = h2_pack(f16_c_scale(a, s));
    if (bid1 < p.batch) { data[bid1 * 32u + lane] = h2_pack(f16_c_scale(b, s)); }
#else
    unsigned int bid = blockIdx.x * (blockDim.x >> 5) + wid;
    if (bid >= p.batch) { return; }
    unsigned int idx = bid * 32u + lane;
    float2 x = f16_w32_fft32(h2_unpack(data[idx]), inv);
    data[idx] = h2_pack(f16_c_scale(x, s));
#endif
}

// N = 64 FP16: 8 x 8 Stockham LDS (32 FFTs / 256-thr blk, 1 barrier, ~24 VGPRs!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_64(unsigned int* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
    extern __shared__ unsigned int smem[];
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 32u + fid;
    unsigned int w_off = fid * 64u;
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

// N = 128 FP16: 16 x 8 Stockham LDS (32 FFTs / 256-thr blk, 1 barrier!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_128(unsigned int* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
    extern __shared__ unsigned int smem[];
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 32u + fid;
    unsigned int w_off = fid * 128u;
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

// N = 256 FP16: 16 x 16 Stockham LDS (16 FFTs / 256-thr blk, 1 barrier!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_256(unsigned int* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
    extern __shared__ unsigned int smem[];
    unsigned int fid = tid >> 4;
    unsigned int lt = tid & 15u;
    unsigned int bid = blockIdx.x * 16u + fid;
    unsigned int w_off = fid * 256u;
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

// N = 512 FP16: ZERO-LDS wave32 16x2x16 DPP on gfx12 with register twiddle recurrence (1 twiddle load vs 15!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_512(unsigned int* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_GFX12
    unsigned int fid = tid >> 5;
    unsigned int lt = tid & 31u;
    unsigned int q = lt & 15u;
    bool half = (lt & 16u) != 0u;
    unsigned int bid = blockIdx.x * 8u + fid;
    if (bid >= p.batch) { return; }
    unsigned int base = bid * 512u;
    float2 v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = h2_unpack(data[base + e * 32u + lt]); }
    f16_bfly16(v, inv);
    {
        float2 w1 = f16_tw512(lt, inv);
        float2 w2 = f16_c_mul(w1, w1);
        float2 w3 = f16_c_mul(w2, w1);
        float2 w4 = f16_c_mul(w2, w2);
        float2 w8 = f16_c_mul(w4, w4);
        float2 w12 = f16_c_mul(w8, w4);
        v[1]  = f16_c_mul(v[1],  w1);
        v[2]  = f16_c_mul(v[2],  w2);
        v[3]  = f16_c_mul(v[3],  w3);
        v[4]  = f16_c_mul(v[4],  w4);
        v[5]  = f16_c_mul(v[5],  f16_c_mul(w4, w1));
        v[6]  = f16_c_mul(v[6],  f16_c_mul(w4, w2));
        v[7]  = f16_c_mul(v[7],  f16_c_mul(w4, w3));
        v[8]  = f16_c_mul(v[8],  w8);
        v[9]  = f16_c_mul(v[9],  f16_c_mul(w8, w1));
        v[10] = f16_c_mul(v[10], f16_c_mul(w8, w2));
        v[11] = f16_c_mul(v[11], f16_c_mul(w8, w3));
        v[12] = f16_c_mul(v[12], w12);
        v[13] = f16_c_mul(v[13], f16_c_mul(w12, w1));
        v[14] = f16_c_mul(v[14], f16_c_mul(w12, w2));
        v[15] = f16_c_mul(v[15], f16_c_mul(w12, w3));
    }
    #pragma unroll
    for (unsigned int k1 = 0u; k1 < 16u; ++k1) {
        float2 o = f16_dpp_xor16(v[k1]);
        v[k1] = f16_c_select(half, f16_c_sub(o, v[k1]), f16_c_add(v[k1], o));
    }
    float2 w32 = f16_c_select(half, f16_tw512(q << 4, inv), make_float2(1.0f, 0.0f));
    #pragma unroll
    for (unsigned int k1 = 0u; k1 < 16u; ++k1) { v[k1] = f16_c_mul(v[k1], w32); }
    f16_dpp_transpose_16x16(v, q);
    f16_bfly16(v, inv);
    float s = p.scale_hi;
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 32u + lt] = h2_pack(f16_c_scale(v[e], s)); }
#else
    extern __shared__ unsigned int smem[];
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int bid = blockIdx.x * 4u + fid;
    unsigned int w_off = fid * 512u;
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
#endif
}

// N = 1024 FP16: 16 x 8 x 8 Stockham LDS (4 FFTs / 256-thr blk, 16.5 KiB LDS, ~48 VGPRs!)
extern "C" __global__ __launch_bounds__(256)
void fft_f16_w32_1024(unsigned int* data, const float2* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned int smem[];
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int bid = blockIdx.x * 4u + fid;
    unsigned int w_off = fid * 1024u;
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
extern "C" __global__ __launch_bounds__(256) void fft_f16_lds_mixed(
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

extern "C" __global__ __launch_bounds__(256) void scale_copy_f16(const unsigned int* src, unsigned int* dst, ScaleCopyParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) { return; }
    dst[gid] = h2_pack(f16_c_scale(h2_unpack(src[gid]), p.scale_hi));
}

// 32x32 bank-conflict-free tiled FP16 complex (`half2` packed in uint) transpose.
extern "C" __global__ __launch_bounds__(256)
void transpose_2d_f16(const unsigned int* src, unsigned int* dst, TransposeParams p) {
    __shared__ unsigned int tile[32][33];
    unsigned int b = blockIdx.z;
    if (b >= p.batch) { return; }
    unsigned int mat_off = b * p.rows * p.cols;
    unsigned int x = blockIdx.x * 32u + threadIdx.x;
    unsigned int y0 = blockIdx.y * 32u + threadIdx.y;

    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int y = y0 + j;
        if (y < p.rows && x < p.cols) {
            tile[threadIdx.y + j][threadIdx.x] = src[mat_off + y * p.cols + x];
        }
    }
    __syncthreads();

    unsigned int ox = blockIdx.y * 32u + threadIdx.x;
    unsigned int oy0 = blockIdx.x * 32u + threadIdx.y;
    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int oy = oy0 + j;
        if (oy < p.cols && ox < p.rows) {
            dst[mat_off + oy * p.rows + ox] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

// ---- FP16 RFFT / IRFFT unpack, pack, and odd-length conversion helpers ----

extern "C" __global__ __launch_bounds__(256)
void rfft_f16_unpack_even(
    const unsigned int* z, unsigned int* spec, const float2* half_twiddles, RfftParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int zbase = b * p.half_n;

    if (k == 0u) {
        float2 z0 = h2_unpack(z[zbase]);
        spec[gid] = h2_pack(make_float2(z0.x + z0.y, 0.0f));
        return;
    }
    if (k == p.half_n) {
        float2 z0 = h2_unpack(z[zbase]);
        spec[gid] = h2_pack(make_float2(z0.x - z0.y, 0.0f));
        return;
    }

    float2 a = h2_unpack(z[zbase + k]);
    float2 bval = f16_c_conj(h2_unpack(z[zbase + (p.half_n - k)]));
    float2 even_part = f16_c_scale(f16_c_add(a, bval), 0.5f);
    float2 odd_part = make_float2(0.5f * (a.y - bval.y), 0.5f * (bval.x - a.x));
    spec[gid] = h2_pack(f16_c_add(even_part, f16_c_mul(odd_part, half_twiddles[k])));
}

extern "C" __global__ __launch_bounds__(256)
void irfft_f16_pack_even(
    const unsigned int* spec, unsigned int* z, const float2* half_twiddles, RfftParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.half_n) { return; }
    unsigned int b = gid / p.half_n;
    unsigned int k = gid - b * p.half_n;
    unsigned int sbase = b * p.spec_len;

    if (k == 0u) {
        float dc = h2_unpack(spec[sbase]).x;
        float nyq = h2_unpack(spec[sbase + p.half_n]).x;
        z[gid] = h2_pack(make_float2(dc + nyq, dc - nyq));
        return;
    }

    float2 a = h2_unpack(spec[sbase + k]);
    float2 bval = f16_c_conj(h2_unpack(spec[sbase + (p.half_n - k)]));
    float2 sum = f16_c_add(a, bval);
    float2 diff = f16_c_sub(a, bval);
    float2 rot = f16_c_mul(diff, f16_c_conj(half_twiddles[k]));
    z[gid] = h2_pack(make_float2(sum.x - rot.y, sum.y + rot.x));
}

extern "C" __global__ __launch_bounds__(256)
void rfft_f16_real_to_complex(const unsigned short* src, unsigned int* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned short raw = src[gid];
    _Float16 h = *reinterpret_cast<const _Float16*>(&raw);
    dst[gid] = h2_pack(make_float2((float)h, 0.0f));
}

extern "C" __global__ __launch_bounds__(256)
void rfft_f16_slice_spectrum(const unsigned int* src, unsigned int* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    dst[gid] = src[b * p.n + k];
}

extern "C" __global__ __launch_bounds__(256)
void rfft_f16_expand_hermitian(const unsigned int* spec, unsigned int* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    unsigned int sbase = b * p.spec_len;
    if (k == 0u) {
        float2 dc = h2_unpack(spec[sbase]);
        dst[gid] = h2_pack(make_float2(dc.x, 0.0f));
    } else if (k < p.spec_len) {
        dst[gid] = spec[sbase + k];
    } else {
        dst[gid] = h2_pack(f16_c_conj(h2_unpack(spec[sbase + (p.n - k)])));
    }
}

extern "C" __global__ __launch_bounds__(256)
void rfft_f16_complex_to_real(const unsigned int* src, unsigned short* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    float re = h2_unpack(src[gid]).x * p.scale_hi;
    _Float16 h = (_Float16)re;
    dst[gid] = *reinterpret_cast<const unsigned short*>(&h);
}
