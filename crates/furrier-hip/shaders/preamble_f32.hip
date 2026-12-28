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
__device__ __forceinline__ Cplx c_select(bool cond, Cplx a, Cplx b) {
    return make_float2(cond ? a.x : b.x, cond ? a.y : b.y);
}
__device__ __forceinline__ double c_norm2_f64(Cplx a) {
    double rx = (double)a.x;
    double ry = (double)a.y;
    return rx * rx + ry * ry;
}
__device__ __forceinline__ double r_to_f64(RealT a) { return (double)a; }

#ifdef FURRIER_GFX12
__device__ __forceinline__ Cplx c_dpp_xor1(Cplx v)  { return make_float2(dpp_xor1_f32(v.x),  dpp_xor1_f32(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor2(Cplx v)  { return make_float2(dpp_xor2_f32(v.x),  dpp_xor2_f32(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor4(Cplx v)  { return make_float2(dpp_xor4_f32(v.x),  dpp_xor4_f32(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor8(Cplx v)  { return make_float2(dpp_xor8_f32(v.x),  dpp_xor8_f32(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor16(Cplx v) { return make_float2(dpp_xor16_f32(v.x), dpp_xor16_f32(v.y)); }
__device__ __forceinline__ Cplx c_dpp_rev5(Cplx v, unsigned int lane) {
    return make_float2(dpp_rev5_f32(v.x, lane), dpp_rev5_f32(v.y, lane));
}
#endif

__device__ __forceinline__ Cplx c_shfl_xor(Cplx v, int mask) {
    return make_float2(__shfl_xor(v.x, mask, 32), __shfl_xor(v.y, mask, 32));
}
__device__ __forceinline__ Cplx c_shfl(Cplx v, int lane) {
    return make_float2(__shfl(v.x, lane, 32), __shfl(v.y, lane, 32));
}
__device__ __forceinline__ Cplx lds_load_raw(const unsigned char* smem, unsigned int p_cap, unsigned int idx) {
    const float* re = reinterpret_cast<const float*>(smem);
    const float* im = re + p_cap;
    return make_float2(re[idx], im[idx]);
}
__device__ __forceinline__ void lds_store_raw(unsigned char* smem, unsigned int p_cap, unsigned int idx, Cplx v) {
    float* re = reinterpret_cast<float*>(smem);
    float* im = re + p_cap;
    re[idx] = v.x;
    im[idx] = v.y;
}
__device__ __forceinline__ Cplx lds_load(const unsigned char* smem, unsigned int p_cap, unsigned int i) {
    return lds_load_raw(smem, p_cap, pad32(i));
}
__device__ __forceinline__ void lds_store(unsigned char* smem, unsigned int p_cap, unsigned int i, Cplx v) {
    lds_store_raw(smem, p_cap, pad32(i), v);
}
