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
__device__ __forceinline__ Cplx c_select(bool cond, Cplx a, Cplx b) {
    return make_double2(cond ? a.x : b.x, cond ? a.y : b.y);
}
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
#ifdef FURRIER_GFX12
__device__ __forceinline__ double d_dpp_xor1(double v) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned int lo = __float_as_uint(dpp_xor1_f32(__uint_as_float((unsigned int)(b & 0xFFFFFFFFULL))));
    unsigned int hi = __float_as_uint(dpp_xor1_f32(__uint_as_float((unsigned int)(b >> 32))));
    return __longlong_as_double((long long)(((unsigned long long)lo) | (((unsigned long long)hi) << 32)));
}
__device__ __forceinline__ double d_dpp_xor2(double v) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned int lo = __float_as_uint(dpp_xor2_f32(__uint_as_float((unsigned int)(b & 0xFFFFFFFFULL))));
    unsigned int hi = __float_as_uint(dpp_xor2_f32(__uint_as_float((unsigned int)(b >> 32))));
    return __longlong_as_double((long long)(((unsigned long long)lo) | (((unsigned long long)hi) << 32)));
}
__device__ __forceinline__ double d_dpp_xor4(double v) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned int lo = __float_as_uint(dpp_xor4_f32(__uint_as_float((unsigned int)(b & 0xFFFFFFFFULL))));
    unsigned int hi = __float_as_uint(dpp_xor4_f32(__uint_as_float((unsigned int)(b >> 32))));
    return __longlong_as_double((long long)(((unsigned long long)lo) | (((unsigned long long)hi) << 32)));
}
__device__ __forceinline__ double d_dpp_xor8(double v) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned int lo = __float_as_uint(dpp_xor8_f32(__uint_as_float((unsigned int)(b & 0xFFFFFFFFULL))));
    unsigned int hi = __float_as_uint(dpp_xor8_f32(__uint_as_float((unsigned int)(b >> 32))));
    return __longlong_as_double((long long)(((unsigned long long)lo) | (((unsigned long long)hi) << 32)));
}
__device__ __forceinline__ double d_dpp_xor16(double v) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned int lo = __float_as_uint(dpp_xor16_f32(__uint_as_float((unsigned int)(b & 0xFFFFFFFFULL))));
    unsigned int hi = __float_as_uint(dpp_xor16_f32(__uint_as_float((unsigned int)(b >> 32))));
    return __longlong_as_double((long long)(((unsigned long long)lo) | (((unsigned long long)hi) << 32)));
}
__device__ __forceinline__ double d_dpp_rev5(double v, unsigned int lane) {
    unsigned long long b = (unsigned long long)__double_as_longlong(v);
    unsigned int lo = __float_as_uint(dpp_rev5_f32(__uint_as_float((unsigned int)(b & 0xFFFFFFFFULL)), lane));
    unsigned int hi = __float_as_uint(dpp_rev5_f32(__uint_as_float((unsigned int)(b >> 32)), lane));
    return __longlong_as_double((long long)(((unsigned long long)lo) | (((unsigned long long)hi) << 32)));
}
__device__ __forceinline__ Cplx c_dpp_xor1(Cplx v)  { return make_double2(d_dpp_xor1(v.x),  d_dpp_xor1(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor2(Cplx v)  { return make_double2(d_dpp_xor2(v.x),  d_dpp_xor2(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor4(Cplx v)  { return make_double2(d_dpp_xor4(v.x),  d_dpp_xor4(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor8(Cplx v)  { return make_double2(d_dpp_xor8(v.x),  d_dpp_xor8(v.y)); }
__device__ __forceinline__ Cplx c_dpp_xor16(Cplx v) { return make_double2(d_dpp_xor16(v.x), d_dpp_xor16(v.y)); }
__device__ __forceinline__ Cplx c_dpp_rev5(Cplx v, unsigned int lane) {
    return make_double2(d_dpp_rev5(v.x, lane), d_dpp_rev5(v.y, lane));
}
#endif

__device__ __forceinline__ Cplx lds_load_raw(const unsigned char* smem, unsigned int p_cap, unsigned int idx) {
    const double* re = reinterpret_cast<const double*>(smem);
    const double* im = re + p_cap;
    return make_double2(re[idx], im[idx]);
}
__device__ __forceinline__ void lds_store_raw(unsigned char* smem, unsigned int p_cap, unsigned int idx, Cplx v) {
    double* re = reinterpret_cast<double*>(smem);
    double* im = re + p_cap;
    re[idx] = v.x;
    im[idx] = v.y;
}
__device__ __forceinline__ Cplx lds_load(const unsigned char* smem, unsigned int p_cap, unsigned int i) {
    return lds_load_raw(smem, p_cap, pad32(i));
}
__device__ __forceinline__ void lds_store(unsigned char* smem, unsigned int p_cap, unsigned int i, Cplx v) {
    lds_store_raw(smem, p_cap, pad32(i), v);
}
