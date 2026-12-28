#define FURRIER_IS_DS 1
typedef float4 Cplx;
typedef float2 RealT;

// Branchless IEEE-754 finite-path error-free transforms (Knuth TwoSum + FMA Dekker TwoProd)
// compiled with -ffp-contract=off so RDNA 4 pairs ops into 1-cycle VOPD v_dual_* instructions!
#pragma clang fp contract(off)
__device__ __forceinline__ float2 ds_two_sum_bfly(float a, float b) {
    float s = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    float e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    return make_float2(s, e);
}
__device__ __forceinline__ float2 ds_quick_two_sum_bfly(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return make_float2(s, e);
}
__device__ __forceinline__ float2 ds_add_bfly(float2 a, float2 b) {
    float2 s = ds_two_sum_bfly(a.x, b.x);
    float lo = __fadd_rn(a.y, b.y);
    return ds_quick_two_sum_bfly(s.x, __fadd_rn(s.y, lo));
}
__device__ __forceinline__ float2 ds_sub_bfly(float2 a, float2 b) {
    float2 s = ds_two_sum_bfly(a.x, -b.x);
    float lo = __fsub_rn(a.y, b.y);
    return ds_quick_two_sum_bfly(s.x, __fadd_rn(s.y, lo));
}
__device__ __forceinline__ float2 ds_mul_bfly(float2 a, float2 b) {
    float p = __fmul_rn(a.x, b.x);
    float e = __fmaf_rn(a.x, b.x, -p);
    e = __fmaf_rn(a.x, b.y, e);
    e = __fmaf_rn(a.y, b.x, e);
    return ds_quick_two_sum_bfly(p, e);
}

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
__device__ __forceinline__ RealT r_add(RealT a, RealT b) { return ds_add_bfly(a, b); }
__device__ __forceinline__ RealT r_sub(RealT a, RealT b) { return ds_sub_bfly(a, b); }
__device__ __forceinline__ RealT r_mul(RealT a, RealT b) { return ds_mul_bfly(a, b); }
__device__ __forceinline__ RealT c_re(Cplx a) { return ds_make(a.x, a.y); }
__device__ __forceinline__ RealT c_im(Cplx a) { return ds_make(a.z, a.w); }
__device__ __forceinline__ Cplx c_neg(Cplx a) { return make_float4(-a.x, -a.y, -a.z, -a.w); }
__device__ __forceinline__ Cplx c_add(Cplx a, Cplx b) {
    float2 re = ds_add_bfly(ds_make(a.x, a.y), ds_make(b.x, b.y));
    float2 im = ds_add_bfly(ds_make(a.z, a.w), ds_make(b.z, b.w));
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_sub(Cplx a, Cplx b) {
    float2 re = ds_sub_bfly(ds_make(a.x, a.y), ds_make(b.x, b.y));
    float2 im = ds_sub_bfly(ds_make(a.z, a.w), ds_make(b.z, b.w));
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_conj(Cplx a) { return make_float4(a.x, a.y, -a.z, -a.w); }
__device__ __forceinline__ Cplx c_mul(Cplx a, Cplx b) {
    float2 ar = ds_make(a.x, a.y);
    float2 ai = ds_make(a.z, a.w);
    float2 br = ds_make(b.x, b.y);
    float2 bi = ds_make(b.z, b.w);
    float2 p0 = ds_mul_bfly(ar, br);
    float2 p1 = ds_mul_bfly(ai, bi);
    float2 p2 = ds_mul_bfly(ar, bi);
    float2 p3 = ds_mul_bfly(ai, br);
    float2 re = ds_sub_bfly(p0, p1);
    float2 im = ds_add_bfly(p2, p3);
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_scale(Cplx a, RealT s) {
    float2 re = ds_mul_bfly(ds_make(a.x, a.y), s);
    float2 im = ds_mul_bfly(ds_make(a.z, a.w), s);
    return make_float4(re.x, re.y, im.x, im.y);
}
__device__ __forceinline__ Cplx c_mul_i(Cplx a) { return make_float4(-a.z, -a.w, a.x, a.y); }
__device__ __forceinline__ Cplx c_mul_neg_i(Cplx a) { return make_float4(a.z, a.w, -a.x, -a.y); }
__device__ __forceinline__ Cplx c_select(bool cond, Cplx a, Cplx b) {
    return make_float4(cond ? a.x : b.x, cond ? a.y : b.y, cond ? a.z : b.z, cond ? a.w : b.w);
}
__device__ __forceinline__ double c_norm2_f64(Cplx a) {
    double rx = (double)a.x + (double)a.y;
    double ry = (double)a.z + (double)a.w;
    return rx * rx + ry * ry;
}
__device__ __forceinline__ double r_to_f64(RealT a) { return (double)a.x + (double)a.y; }

#ifdef FURRIER_GFX12
__device__ __forceinline__ Cplx c_dpp_xor1(Cplx v) {
    return make_float4(dpp_xor1_f32(v.x), dpp_xor1_f32(v.y), dpp_xor1_f32(v.z), dpp_xor1_f32(v.w));
}
__device__ __forceinline__ Cplx c_dpp_xor2(Cplx v) {
    return make_float4(dpp_xor2_f32(v.x), dpp_xor2_f32(v.y), dpp_xor2_f32(v.z), dpp_xor2_f32(v.w));
}
__device__ __forceinline__ Cplx c_dpp_xor4(Cplx v) {
    return make_float4(dpp_xor4_f32(v.x), dpp_xor4_f32(v.y), dpp_xor4_f32(v.z), dpp_xor4_f32(v.w));
}
__device__ __forceinline__ Cplx c_dpp_xor8(Cplx v) {
    return make_float4(dpp_xor8_f32(v.x), dpp_xor8_f32(v.y), dpp_xor8_f32(v.z), dpp_xor8_f32(v.w));
}
__device__ __forceinline__ Cplx c_dpp_xor16(Cplx v) {
    return make_float4(dpp_xor16_f32(v.x), dpp_xor16_f32(v.y), dpp_xor16_f32(v.z), dpp_xor16_f32(v.w));
}
__device__ __forceinline__ Cplx c_dpp_rev5(Cplx v, unsigned int lane) {
    return make_float4(
        dpp_rev5_f32(v.x, lane), dpp_rev5_f32(v.y, lane),
        dpp_rev5_f32(v.z, lane), dpp_rev5_f32(v.w, lane));
}
#endif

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
__device__ __forceinline__ Cplx lds_load_raw(const unsigned char* smem, unsigned int p_cap, unsigned int idx) {
    const float* r0 = reinterpret_cast<const float*>(smem);
    const float* r1 = r0 + p_cap;
    const float* i0 = r1 + p_cap;
    const float* i1 = i0 + p_cap;
    return make_float4(r0[idx], r1[idx], i0[idx], i1[idx]);
}
__device__ __forceinline__ void lds_store_raw(unsigned char* smem, unsigned int p_cap, unsigned int idx, Cplx v) {
    float* r0 = reinterpret_cast<float*>(smem);
    float* r1 = r0 + p_cap;
    float* i0 = r1 + p_cap;
    float* i1 = i0 + p_cap;
    r0[idx] = v.x; r1[idx] = v.y; i0[idx] = v.z; i1[idx] = v.w;
}
__device__ __forceinline__ Cplx lds_load(const unsigned char* smem, unsigned int p_cap, unsigned int i) {
    return lds_load_raw(smem, p_cap, pad32(i));
}
__device__ __forceinline__ void lds_store(unsigned char* smem, unsigned int p_cap, unsigned int i, Cplx v) {
    lds_store_raw(smem, p_cap, pad32(i), v);
}
