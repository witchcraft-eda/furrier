// ---- Branchless wave32 radix-4x8 intra-wavefront FFT-32 (ZERO s_cbranch_execz, ZERO ds_bpermute on gfx12!) ----

__device__ __forceinline__ void wave32_fft32_twiddles(unsigned int lane, bool inv, Cplx* out_w32, Cplx* out_w8) {
    unsigned int k1 = ((lane >> 4) & 1u) | ((lane >> 2) & 2u);
    unsigned int n2 = lane & 7u;
    *out_w32 = tw256((k1 * n2) << 3, inv);
    unsigned int r8_k = ((lane & 4u) != 0u) ? (lane & 3u) : 0u;
    *out_w8 = tw256(r8_k << 5, inv);
}

__device__ __forceinline__ Cplx wave32_fft32_pre(Cplx x, Cplx w32, Cplx w8, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    bool h16 = (lane & 16u) != 0u;
    bool r24 = (lane & 24u) == 24u;
    bool h8  = (lane & 8u) != 0u;
    bool h4  = (lane & 4u) != 0u;
    bool h2  = (lane & 2u) != 0u;
    bool r3  = (lane & 3u) == 3u;
    bool h1  = (lane & 1u) != 0u;

    {
#ifdef FURRIER_GFX12
        Cplx o = c_dpp_xor16(x);
#else
        Cplx o = c_shfl_xor(x, 16);
#endif
        x = c_add(c_select(h16, o, x), c_select(h16, c_neg(x), o));
        Cplx xr = inv ? c_mul_i(x) : c_mul_neg_i(x);
        x = c_select(r24, xr, x);
    }
    {
#ifdef FURRIER_GFX12
        Cplx o = c_dpp_xor8(x);
#else
        Cplx o = c_shfl_xor(x, 8);
#endif
        x = c_add(c_select(h8, o, x), c_select(h8, c_neg(x), o));
    }
    x = c_mul(x, w32);
    {
#ifdef FURRIER_GFX12
        Cplx o = c_dpp_xor4(x);
#else
        Cplx o = c_shfl_xor(x, 4);
#endif
        x = c_add(c_select(h4, o, x), c_select(h4, c_neg(x), o));
        x = c_mul(x, w8);
    }
    {
#ifdef FURRIER_GFX12
        Cplx o = c_dpp_xor2(x);
#else
        Cplx o = c_shfl_xor(x, 2);
#endif
        x = c_add(c_select(h2, o, x), c_select(h2, c_neg(x), o));
        Cplx xr = inv ? c_mul_i(x) : c_mul_neg_i(x);
        x = c_select(r3, xr, x);
    }
    {
#ifdef FURRIER_GFX12
        Cplx o = c_dpp_xor1(x);
#else
        Cplx o = c_shfl_xor(x, 1);
#endif
        x = c_add(c_select(h1, o, x), c_select(h1, c_neg(x), o));
    }
#ifdef FURRIER_GFX12
    return c_dpp_rev5(x, lane);
#else
    unsigned int rev5 =
        ((lane & 1u) << 4) | ((lane & 2u) << 2) | (lane & 4u) | ((lane & 8u) >> 2) | ((lane & 16u) >> 4);
    return c_shfl(x, (int)rev5);
#endif
}

// 2x-ILP interleaved branchless wave32_fft32 pair (unlocks VOPD v_dual_* & hides permlane/DPP latency!).
__device__ __forceinline__ void wave32_fft32_x2(Cplx* pa, Cplx* pb, Cplx w32, Cplx w8, bool inv) {
    unsigned int lane = threadIdx.x & 31u;
    bool h16 = (lane & 16u) != 0u;
    bool r24 = (lane & 24u) == 24u;
    bool h8  = (lane & 8u) != 0u;
    bool h4  = (lane & 4u) != 0u;
    bool h2  = (lane & 2u) != 0u;
    bool r3  = (lane & 3u) == 3u;
    bool h1  = (lane & 1u) != 0u;
    Cplx a = *pa;
    Cplx b = *pb;

    {
#ifdef FURRIER_GFX12
        Cplx oa = c_dpp_xor16(a);
        Cplx ob = c_dpp_xor16(b);
#else
        Cplx oa = c_shfl_xor(a, 16);
        Cplx ob = c_shfl_xor(b, 16);
#endif
        a = c_add(c_select(h16, oa, a), c_select(h16, c_neg(a), oa));
        b = c_add(c_select(h16, ob, b), c_select(h16, c_neg(b), ob));
        Cplx ar = inv ? c_mul_i(a) : c_mul_neg_i(a);
        Cplx br = inv ? c_mul_i(b) : c_mul_neg_i(b);
        a = c_select(r24, ar, a);
        b = c_select(r24, br, b);
    }
    {
#ifdef FURRIER_GFX12
        Cplx oa = c_dpp_xor8(a);
        Cplx ob = c_dpp_xor8(b);
#else
        Cplx oa = c_shfl_xor(a, 8);
        Cplx ob = c_shfl_xor(b, 8);
#endif
        a = c_add(c_select(h8, oa, a), c_select(h8, c_neg(a), oa));
        b = c_add(c_select(h8, ob, b), c_select(h8, c_neg(b), ob));
    }
    a = c_mul(a, w32);
    b = c_mul(b, w32);
    {
#ifdef FURRIER_GFX12
        Cplx oa = c_dpp_xor4(a);
        Cplx ob = c_dpp_xor4(b);
#else
        Cplx oa = c_shfl_xor(a, 4);
        Cplx ob = c_shfl_xor(b, 4);
#endif
        a = c_add(c_select(h4, oa, a), c_select(h4, c_neg(a), oa));
        b = c_add(c_select(h4, ob, b), c_select(h4, c_neg(b), ob));
        a = c_mul(a, w8);
        b = c_mul(b, w8);
    }
    {
#ifdef FURRIER_GFX12
        Cplx oa = c_dpp_xor2(a);
        Cplx ob = c_dpp_xor2(b);
#else
        Cplx oa = c_shfl_xor(a, 2);
        Cplx ob = c_shfl_xor(b, 2);
#endif
        a = c_add(c_select(h2, oa, a), c_select(h2, c_neg(a), oa));
        b = c_add(c_select(h2, ob, b), c_select(h2, c_neg(b), ob));
        Cplx ar = inv ? c_mul_i(a) : c_mul_neg_i(a);
        Cplx br = inv ? c_mul_i(b) : c_mul_neg_i(b);
        a = c_select(r3, ar, a);
        b = c_select(r3, br, b);
    }
    {
#ifdef FURRIER_GFX12
        Cplx oa = c_dpp_xor1(a);
        Cplx ob = c_dpp_xor1(b);
#else
        Cplx oa = c_shfl_xor(a, 1);
        Cplx ob = c_shfl_xor(b, 1);
#endif
        a = c_add(c_select(h1, oa, a), c_select(h1, c_neg(a), oa));
        b = c_add(c_select(h1, ob, b), c_select(h1, c_neg(b), ob));
    }
#ifdef FURRIER_GFX12
    *pa = c_dpp_rev5(a, lane);
    *pb = c_dpp_rev5(b, lane);
#else
    unsigned int rev5 =
        ((lane & 1u) << 4) | ((lane & 2u) << 2) | (lane & 4u) | ((lane & 8u) >> 2) | ((lane & 16u) >> 4);
    *pa = c_shfl(a, (int)rev5);
    *pb = c_shfl(b, (int)rev5);
#endif
}

__device__ __forceinline__ Cplx wave32_fft32(Cplx x, bool inv) {
    Cplx w32, w8;
    wave32_fft32_twiddles(threadIdx.x & 31u, inv, &w32, &w8);
    return wave32_fft32_pre(x, w32, w8, inv);
}

#if defined(FURRIER_GFX12) && defined(FURRIER_IS_F32)
// ---- Zero-LDS In-Register Row-DPP & Coalesced Wave32 FFT Cores (gfx1201 FP32) ----

// In-register 8x8 butterfly-XOR matrix transpose across 8 aligned lanes (12 complex DPP ops, 0 LDS!).
__device__ __forceinline__ void dpp_transpose_8x8(Cplx* v, unsigned int lt) {
    bool h0 = (lt & 1u) != 0u;
    #pragma unroll
    for (unsigned int i = 0u; i < 8u; i += 2u) {
        Cplx s = c_select(h0, v[i], v[i + 1u]);
        Cplx r = c_dpp_xor1(s);
        v[i]      = c_select(h0, r, v[i]);
        v[i + 1u] = c_select(h0, v[i + 1u], r);
    }
    bool h1 = (lt & 2u) != 0u;
    #pragma unroll
    for (unsigned int g = 0u; g < 8u; g += 4u) {
        #pragma unroll
        for (unsigned int k = 0u; k < 2u; ++k) {
            unsigned int i = g + k;
            Cplx s = c_select(h1, v[i], v[i + 2u]);
            Cplx r = c_dpp_xor2(s);
            v[i]      = c_select(h1, r, v[i]);
            v[i + 2u] = c_select(h1, v[i + 2u], r);
        }
    }
    bool h2 = (lt & 4u) != 0u;
    #pragma unroll
    for (unsigned int k = 0u; k < 4u; ++k) {
        Cplx s = c_select(h2, v[k], v[k + 4u]);
        Cplx r = c_dpp_xor4(s);
        v[k]      = c_select(h2, r, v[k]);
        v[k + 4u] = c_select(h2, v[k + 4u], r);
    }
}

// Zero-LDS N = 64 FP32 FFT across 8 aligned lanes (1 twiddle load + register recurrence!).
__device__ __forceinline__ void fft64_dpp_8x8(Cplx* v, unsigned int lt, bool inv) {
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    dpp_transpose_8x8(v, lt);
    Cplx w1 = tw512(lt << 3, inv);
    Cplx w2 = c_mul(w1, w1);
    Cplx w3 = c_mul(w2, w1);
    Cplx w4 = c_mul(w2, w2);
    v[1] = c_mul(v[1], w1);
    v[2] = c_mul(v[2], w2);
    v[3] = c_mul(v[3], w3);
    v[4] = c_mul(v[4], w4);
    v[5] = c_mul(v[5], c_mul(w4, w1));
    v[6] = c_mul(v[6], c_mul(w4, w2));
    v[7] = c_mul(v[7], c_mul(w4, w3));
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
}

// In-register 16x16 butterfly-XOR matrix transpose across a 16-lane half-wave (32 complex DPP ops, 0 LDS!).
__device__ __forceinline__ void dpp_transpose_16x16(Cplx* v, unsigned int lt) {
    bool h0 = (lt & 1u) != 0u;
    #pragma unroll
    for (unsigned int i = 0u; i < 16u; i += 2u) {
        Cplx s = c_select(h0, v[i], v[i + 1u]);
        Cplx r = c_dpp_xor1(s);
        v[i]      = c_select(h0, r, v[i]);
        v[i + 1u] = c_select(h0, v[i + 1u], r);
    }
    bool h1 = (lt & 2u) != 0u;
    #pragma unroll
    for (unsigned int g = 0u; g < 16u; g += 4u) {
        #pragma unroll
        for (unsigned int k = 0u; k < 2u; ++k) {
            unsigned int i = g + k;
            Cplx s = c_select(h1, v[i], v[i + 2u]);
            Cplx r = c_dpp_xor2(s);
            v[i]      = c_select(h1, r, v[i]);
            v[i + 2u] = c_select(h1, v[i + 2u], r);
        }
    }
    bool h2 = (lt & 4u) != 0u;
    #pragma unroll
    for (unsigned int g = 0u; g < 16u; g += 8u) {
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            unsigned int i = g + k;
            Cplx s = c_select(h2, v[i], v[i + 4u]);
            Cplx r = c_dpp_xor4(s);
            v[i]      = c_select(h2, r, v[i]);
            v[i + 4u] = c_select(h2, v[i + 4u], r);
        }
    }
    bool h3 = (lt & 8u) != 0u;
    #pragma unroll
    for (unsigned int k = 0u; k < 8u; ++k) {
        Cplx s = c_select(h3, v[k], v[k + 8u]);
        Cplx r = c_dpp_xor8(s);
        v[k]      = c_select(h3, r, v[k]);
        v[k + 8u] = c_select(h3, v[k + 8u], r);
    }
}

// Balanced 3-depth register twiddle tree for 16 elements (1 global_load instead of 15!).
__device__ __forceinline__ void apply_tw16_recurrence(Cplx* v, Cplx w1) {
    Cplx w2 = c_mul(w1, w1);
    Cplx w3 = c_mul(w2, w1);
    Cplx w4 = c_mul(w2, w2);
    Cplx w8 = c_mul(w4, w4);
    Cplx w12 = c_mul(w8, w4);
    v[1]  = c_mul(v[1],  w1);
    v[2]  = c_mul(v[2],  w2);
    v[3]  = c_mul(v[3],  w3);
    v[4]  = c_mul(v[4],  w4);
    v[5]  = c_mul(v[5],  c_mul(w4, w1));
    v[6]  = c_mul(v[6],  c_mul(w4, w2));
    v[7]  = c_mul(v[7],  c_mul(w4, w3));
    v[8]  = c_mul(v[8],  w8);
    v[9]  = c_mul(v[9],  c_mul(w8, w1));
    v[10] = c_mul(v[10], c_mul(w8, w2));
    v[11] = c_mul(v[11], c_mul(w8, w3));
    v[12] = c_mul(v[12], w12);
    v[13] = c_mul(v[13], c_mul(w12, w1));
    v[14] = c_mul(v[14], c_mul(w12, w2));
    v[15] = c_mul(v[15], c_mul(w12, w3));
}

// Zero-LDS N = 128 FP32 FFT across 8 aligned lanes (used by legacy LDS helpers).
__device__ __forceinline__ void fft128_dpp_16x8(Cplx* v, unsigned int lt, bool inv) {
    bfly16(v, inv);
    dpp_transpose_8x8(&v[0], lt);
    dpp_transpose_8x8(&v[8], lt);
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 8u + lt;
        Cplx* vp = &v[u * 8u];
        Cplx w1 = tw512(j << 2, inv);
        Cplx w2 = c_mul(w1, w1);
        Cplx w3 = c_mul(w2, w1);
        Cplx w4 = c_mul(w2, w2);
        vp[1] = c_mul(vp[1], w1);
        vp[2] = c_mul(vp[2], w2);
        vp[3] = c_mul(vp[3], w3);
        vp[4] = c_mul(vp[4], w4);
        vp[5] = c_mul(vp[5], c_mul(w4, w1));
        vp[6] = c_mul(vp[6], c_mul(w4, w2));
        vp[7] = c_mul(vp[7], c_mul(w4, w3));
        bfly8(vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7], inv, vp);
    }
}

// Zero-LDS N = 256 FP32 FFT across 16-lane half-wave (1 twiddle load instead of 15!).
__device__ __forceinline__ void fft256_dpp_16x16(Cplx* v, unsigned int lt, bool inv) {
    bfly16(v, inv);
    dpp_transpose_16x16(v, lt);
    apply_tw16_recurrence(v, tw512(lt << 1, inv));
    bfly16(v, inv);
}

// Zero-LDS N = 512 FP32 FFT across 1 wave32 (100% 256B coalesced, 1 twiddle load instead of 15!).
__device__ __forceinline__ void fft512_dpp_wave32(Cplx* v, unsigned int lt, bool inv) {
    unsigned int q = lt & 15u;
    bool half = (lt & 16u) != 0u;
    bfly16(v, inv);
    apply_tw16_recurrence(v, tw512(lt, inv));
    // Radix-2 across half-waves via hardware v_permlanex16_b32 (0 LDS, 0 ds_bpermute!)
    #pragma unroll
    for (unsigned int k1 = 0u; k1 < 16u; ++k1) {
        Cplx o = c_dpp_xor16(v[k1]);
        v[k1] = c_select(half, c_sub(o, v[k1]), c_add(v[k1], o));
    }
    Cplx w32 = c_select(half, tw512(q << 4, inv), make_float2(1.0f, 0.0f));
    #pragma unroll
    for (unsigned int k1 = 0u; k1 < 16u; ++k1) {
        v[k1] = c_mul(v[k1], w32);
    }
    dpp_transpose_16x16(v, q);
    bfly16(v, inv);
}

// Zero-LDS wave32 DIF 64-pt FFT: input v[e] = x[e*32+lane] -> output v[e] = X[2*lane + e] (256B coalesced!).
__device__ __forceinline__ void wave32_fft64_dif(Cplx* v, unsigned int lane, Cplx w32, Cplx w8, bool inv) {
    Cplx a = c_add(v[0], v[1]);
    Cplx b = c_mul(c_sub(v[0], v[1]), tw512(lane << 3, inv));
    wave32_fft32_x2(&a, &b, w32, w8, inv);
    v[0] = a;
    v[1] = b;
}

// Zero-LDS wave32 DIF 128-pt FFT: input v[e] = x[e*32+lane] -> output v[e] = X[4*lane + e] (b128 coalesced!).
__device__ __forceinline__ void wave32_fft128_dif(Cplx* v, unsigned int lane, Cplx w32, Cplx w8, bool inv) {
    bfly4(v[0], v[1], v[2], v[3], inv, v);
    Cplx w1 = tw512(lane << 2, inv);
    Cplx w2 = c_mul(w1, w1);
    v[1] = c_mul(v[1], w1);
    v[2] = c_mul(v[2], w2);
    v[3] = c_mul(v[3], c_mul(w2, w1));
    wave32_fft32_x2(&v[0], &v[1], w32, w8, inv);
    wave32_fft32_x2(&v[2], &v[3], w32, w8, inv);
}

// Zero-LDS wave32 DIF 256-pt FFT: input v[e] = x[e*32+lane] -> output v[e] = X[8*lane + e] (b128 coalesced!).
__device__ __forceinline__ void wave32_fft256_dif(Cplx* v, unsigned int lane, Cplx w32, Cplx w8, bool inv) {
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    Cplx w1 = tw512(lane << 1, inv);
    Cplx w2 = c_mul(w1, w1);
    Cplx w3 = c_mul(w2, w1);
    Cplx w4 = c_mul(w2, w2);
    v[1] = c_mul(v[1], w1);
    v[2] = c_mul(v[2], w2);
    v[3] = c_mul(v[3], w3);
    v[4] = c_mul(v[4], w4);
    v[5] = c_mul(v[5], c_mul(w4, w1));
    v[6] = c_mul(v[6], c_mul(w4, w2));
    v[7] = c_mul(v[7], c_mul(w4, w3));
    wave32_fft32_x2(&v[0], &v[1], w32, w8, inv);
    wave32_fft32_x2(&v[2], &v[3], w32, w8, inv);
    wave32_fft32_x2(&v[4], &v[5], w32, w8, inv);
    wave32_fft32_x2(&v[6], &v[7], w32, w8, inv);
}
#endif

// ---- Zero-shuffle register-blocked Stockham / Row-DPP LDS FFT cores (ZERO ds_bpermute, 0 VGPR spills!) ----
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

// N = 64: 8 x 8 (8 threads/FFT, R = 8 regs; zero internal barriers on gfx12 FP32 via 8x8 Row-DPP!)
__device__ __forceinline__ void stockham_lds_64(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 8u + lt); }
#if defined(FURRIER_GFX12) && defined(FURRIER_IS_F32)
    fft64_dpp_8x8(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 8u + lt, v[e]); }
    __syncthreads();
#else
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
#endif
}

// N = 128: FP32 uses 16 x 8 (8 thr/FFT, zero internal LDS on gfx12!); DS/FP64 uses 8 x 4 x 4 (16 thr/FFT, 2x-ILP VOPD!)
__device__ __forceinline__ void stockham_lds_128(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 8u + lt); }
#ifdef FURRIER_GFX12
    fft128_dpp_16x8(v, lt, inv);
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
#endif
#else
    // 16 threads/FFT: 8 x 4 x 4 with 2x-ILP bfly4_x2 (VOPD dual-issue!)
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 16u + lt); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    __syncthreads();
    // Stage 1: r = 4, m = 8, q = 4 (2 interleaved butterflies via bfly4_x2!)
    {
        unsigned int idx0 = lt;
        unsigned int j0 = idx0 >> 2;
        unsigned int sb0 = w_off + j0 * 16u + (idx0 & 3u);
        unsigned int idx1 = 16u + lt;
        unsigned int j1 = idx1 >> 2;
        unsigned int sb1 = w_off + j1 * 16u + (idx1 & 3u);
        Cplx a0 = lds_load(smem_raw, p_cap, sb0);
        Cplx b0 = lds_load(smem_raw, p_cap, sb1);
        Cplx a1 = c_mul(lds_load(smem_raw, p_cap, sb0 + 4u),  tw512((1u * j0) << 4, inv));
        Cplx b1 = c_mul(lds_load(smem_raw, p_cap, sb1 + 4u),  tw512((1u * j1) << 4, inv));
        Cplx a2 = c_mul(lds_load(smem_raw, p_cap, sb0 + 8u),  tw512((2u * j0) << 4, inv));
        Cplx b2 = c_mul(lds_load(smem_raw, p_cap, sb1 + 8u),  tw512((2u * j1) << 4, inv));
        Cplx a3 = c_mul(lds_load(smem_raw, p_cap, sb0 + 12u), tw512((3u * j0) << 4, inv));
        Cplx b3 = c_mul(lds_load(smem_raw, p_cap, sb1 + 12u), tw512((3u * j1) << 4, inv));
        bfly4_x2(a0, a1, a2, a3, b0, b1, b2, b3, inv, &v[0], &v[4]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 16u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + idx, v[u * 4u + e]); }
    }
    __syncthreads();
    // Stage 2: r = 4, m = 32, q = 1 (2 interleaved butterflies via bfly4_x2!)
    {
        unsigned int j0 = lt;
        unsigned int sb0 = w_off + j0 * 4u;
        unsigned int j1 = 16u + lt;
        unsigned int sb1 = w_off + j1 * 4u;
        Cplx a0 = lds_load(smem_raw, p_cap, sb0);
        Cplx b0 = lds_load(smem_raw, p_cap, sb1);
        Cplx a1 = c_mul(lds_load(smem_raw, p_cap, sb0 + 1u), tw512((1u * j0) << 2, inv));
        Cplx b1 = c_mul(lds_load(smem_raw, p_cap, sb1 + 1u), tw512((1u * j1) << 2, inv));
        Cplx a2 = c_mul(lds_load(smem_raw, p_cap, sb0 + 2u), tw512((2u * j0) << 2, inv));
        Cplx b2 = c_mul(lds_load(smem_raw, p_cap, sb1 + 2u), tw512((2u * j1) << 2, inv));
        Cplx a3 = c_mul(lds_load(smem_raw, p_cap, sb0 + 3u), tw512((3u * j0) << 2, inv));
        Cplx b3 = c_mul(lds_load(smem_raw, p_cap, sb1 + 3u), tw512((3u * j1) << 2, inv));
        bfly4_x2(a0, a1, a2, a3, b0, b1, b2, b3, inv, &v[0], &v[4]);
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

// N = 256: FP32 uses 16 x 16 (zero internal LDS on gfx12!); DS/FP64 uses 8 x 8 x 4 (2x-ILP VOPD!)
__device__ __forceinline__ void stockham_lds_256(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
#ifdef FURRIER_IS_F32
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 16u + lt); }
#ifdef FURRIER_GFX12
    fft256_dpp_16x16(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 16u + lt, v[e]); }
    __syncthreads();
#else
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
#endif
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
    // Stage 2: r = 4, m = 64, q = 1 (2 interleaved butterflies via bfly4_x2!)
    {
        unsigned int j0 = lt;
        unsigned int sb0 = w_off + j0 * 4u;
        unsigned int j1 = 32u + lt;
        unsigned int sb1 = w_off + j1 * 4u;
        Cplx a0 = lds_load(smem_raw, p_cap, sb0);
        Cplx b0 = lds_load(smem_raw, p_cap, sb1);
        Cplx a1 = c_mul(lds_load(smem_raw, p_cap, sb0 + 1u), tw512((1u * j0) << 1, inv));
        Cplx b1 = c_mul(lds_load(smem_raw, p_cap, sb1 + 1u), tw512((1u * j1) << 1, inv));
        Cplx a2 = c_mul(lds_load(smem_raw, p_cap, sb0 + 2u), tw512((2u * j0) << 1, inv));
        Cplx b2 = c_mul(lds_load(smem_raw, p_cap, sb1 + 2u), tw512((2u * j1) << 1, inv));
        Cplx a3 = c_mul(lds_load(smem_raw, p_cap, sb0 + 3u), tw512((3u * j0) << 1, inv));
        Cplx b3 = c_mul(lds_load(smem_raw, p_cap, sb1 + 3u), tw512((3u * j1) << 1, inv));
        bfly4_x2(a0, a1, a2, a3, b0, b1, b2, b3, inv, &v[0], &v[4]);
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

// N = 512: FP32 on gfx12 uses zero-LDS wave32 (32 thr/FFT, 16x2x16); DS/FP64/non-gfx12 uses 8 x 8 x 8 (64 thr/FFT)
__device__ __forceinline__ void stockham_lds_512(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt, bool inv)
{
#if defined(FURRIER_IS_F32) && defined(FURRIER_GFX12)
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 32u + lt); }
    fft512_dpp_wave32(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + lt, v[e]); }
    __syncthreads();
#else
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
#endif
}

// N = 1024: FP32 on gfx12 uses 16 x 64 (bfly16 + fft64_dpp_8x8, 64 thr/FFT, 1 twiddle load + recurrence!);
// non-gfx12 uses 16 x 8 x 8; DS/FP64 uses 8 x 8 x 4 x 4.
__device__ __forceinline__ void stockham_lds_1024(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt,
    const Cplx* tw_final, bool inv)
{
#ifdef FURRIER_IS_F32
#ifdef FURRIER_GFX12
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 64u + lt); }
    bfly16(v, inv);
    Cplx w1 = tw_final[lt];
    if (inv) { w1 = c_conj(w1); }
    apply_tw16_recurrence(v, w1);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 64u + lt, v[e]); }
    __syncthreads();
    unsigned int g = lt >> 3;
    unsigned int lane8 = lt & 7u;
    Cplx z0[8], z1[8];
    #pragma unroll
    for (unsigned int k = 0u; k < 8u; ++k) {
        z0[k] = lds_load(smem_raw, p_cap, w_off + g * 64u + k * 8u + lane8);
        z1[k] = lds_load(smem_raw, p_cap, w_off + (8u + g) * 64u + k * 8u + lane8);
    }
    fft64_dpp_8x8(z0, lane8, inv);
    fft64_dpp_8x8(z1, lane8, inv);
    __syncthreads();
    #pragma unroll
    for (unsigned int m2 = 0u; m2 < 8u; ++m2) {
        unsigned int k2 = m2 * 8u + lane8;
        lds_store(smem_raw, p_cap, w_off + k2 * 16u + g,      z0[m2]);
        lds_store(smem_raw, p_cap, w_off + k2 * 16u + 8u + g, z1[m2]);
    }
    __syncthreads();
#else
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
#endif
#else
    // 128 threads/FFT: 8 x 8 x 4 x 4 with 2x-ILP bfly4_x2 (VOPD dual-issue!)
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
    // Stage 2: r = 4, m = 64, q = 4 (2 interleaved butterflies via bfly4_x2!)
    {
        unsigned int idx0 = lt;
        unsigned int j0 = idx0 >> 2;
        unsigned int sb0 = w_off + j0 * 16u + (idx0 & 3u);
        unsigned int idx1 = 128u + lt;
        unsigned int j1 = idx1 >> 2;
        unsigned int sb1 = w_off + j1 * 16u + (idx1 & 3u);
        Cplx a0 = lds_load(smem_raw, p_cap, sb0);
        Cplx b0 = lds_load(smem_raw, p_cap, sb1);
        Cplx a1 = c_mul(lds_load(smem_raw, p_cap, sb0 + 4u),  tw512((1u * j0) << 1, inv));
        Cplx b1 = c_mul(lds_load(smem_raw, p_cap, sb1 + 4u),  tw512((1u * j1) << 1, inv));
        Cplx a2 = c_mul(lds_load(smem_raw, p_cap, sb0 + 8u),  tw512((2u * j0) << 1, inv));
        Cplx b2 = c_mul(lds_load(smem_raw, p_cap, sb1 + 8u),  tw512((2u * j1) << 1, inv));
        Cplx a3 = c_mul(lds_load(smem_raw, p_cap, sb0 + 12u), tw512((3u * j0) << 1, inv));
        Cplx b3 = c_mul(lds_load(smem_raw, p_cap, sb1 + 12u), tw512((3u * j1) << 1, inv));
        bfly4_x2(a0, a1, a2, a3, b0, b1, b2, b3, inv, &v[0], &v[4]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int idx = u * 128u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 256u + idx, v[u * 4u + e]); }
    }
    __syncthreads();
    // Stage 3: r = 4, m = 256, q = 1 (2 interleaved butterflies via bfly4_x2!)
    {
        unsigned int j0 = lt;
        unsigned int sb0 = w_off + j0 * 4u;
        unsigned int j1 = 128u + lt;
        unsigned int sb1 = w_off + j1 * 4u;
        Cplx w1a = tw_final[j0];        if (inv) { w1a = c_conj(w1a); }
        Cplx w1b = tw_final[j1];        if (inv) { w1b = c_conj(w1b); }
        Cplx w2a = tw_final[256u + j0]; if (inv) { w2a = c_conj(w2a); }
        Cplx w2b = tw_final[256u + j1]; if (inv) { w2b = c_conj(w2b); }
        Cplx w3a = tw_final[512u + j0]; if (inv) { w3a = c_conj(w3a); }
        Cplx w3b = tw_final[512u + j1]; if (inv) { w3b = c_conj(w3b); }
        Cplx a0 = lds_load(smem_raw, p_cap, sb0);
        Cplx b0 = lds_load(smem_raw, p_cap, sb1);
        Cplx a1 = c_mul(lds_load(smem_raw, p_cap, sb0 + 1u), w1a);
        Cplx b1 = c_mul(lds_load(smem_raw, p_cap, sb1 + 1u), w1b);
        Cplx a2 = c_mul(lds_load(smem_raw, p_cap, sb0 + 2u), w2a);
        Cplx b2 = c_mul(lds_load(smem_raw, p_cap, sb1 + 2u), w2b);
        Cplx a3 = c_mul(lds_load(smem_raw, p_cap, sb0 + 3u), w3a);
        Cplx b3 = c_mul(lds_load(smem_raw, p_cap, sb1 + 3u), w3b);
        bfly4_x2(a0, a1, a2, a3, b0, b1, b2, b3, inv, &v[0], &v[4]);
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
    // Stage 3: r = 4, m = 512, q = 1 (2 interleaved butterflies via bfly4_x2!)
    {
        unsigned int j0 = lt;
        unsigned int sb0 = w_off + j0 * 4u;
        unsigned int j1 = 256u + lt;
        unsigned int sb1 = w_off + j1 * 4u;
        Cplx w1a = tw_final[j0];         if (inv) { w1a = c_conj(w1a); }
        Cplx w1b = tw_final[j1];         if (inv) { w1b = c_conj(w1b); }
        Cplx w2a = tw_final[512u + j0];  if (inv) { w2a = c_conj(w2a); }
        Cplx w2b = tw_final[512u + j1];  if (inv) { w2b = c_conj(w2b); }
        Cplx w3a = tw_final[1024u + j0]; if (inv) { w3a = c_conj(w3a); }
        Cplx w3b = tw_final[1024u + j1]; if (inv) { w3b = c_conj(w3b); }
        Cplx a0 = lds_load(smem_raw, p_cap, sb0);
        Cplx b0 = lds_load(smem_raw, p_cap, sb1);
        Cplx a1 = c_mul(lds_load(smem_raw, p_cap, sb0 + 1u), w1a);
        Cplx b1 = c_mul(lds_load(smem_raw, p_cap, sb1 + 1u), w1b);
        Cplx a2 = c_mul(lds_load(smem_raw, p_cap, sb0 + 2u), w2a);
        Cplx b2 = c_mul(lds_load(smem_raw, p_cap, sb1 + 2u), w2b);
        Cplx a3 = c_mul(lds_load(smem_raw, p_cap, sb0 + 3u), w3a);
        Cplx b3 = c_mul(lds_load(smem_raw, p_cap, sb1 + 3u), w3b);
        bfly4_x2(a0, a1, a2, a3, b0, b1, b2, b3, inv, &v[0], &v[4]);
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

#ifndef FURRIER_IS_F32
// Exact-64 KiB 0-bank-conflict XOR-swizzled N = 4096 DS/FP64 Stockham core (8 x 8 x 8 x 8, 512 thr/FFT!).
__device__ __forceinline__ void stockham_lds_4096_swz(
    unsigned char* smem_raw, unsigned int lt, const Cplx* tw_final, bool inv)
{
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load_raw(smem_raw, 4096u, swz4096(e * 512u + lt)); }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + lt), v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 8, q = 64 (twiddles from __constant__ TW512_TBL!)
    {
        unsigned int j = lt >> 6;
        unsigned int lane = lt & 63u;
        unsigned int sb = j * 512u + lane;
        v[0] = lds_load_raw(smem_raw, 4096u, swz4096(sb));
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load_raw(smem_raw, 4096u, swz4096(sb + e * 64u)), tw512((e * j) << 3, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + lt), v[e]); }
    __syncthreads();
    // Stage 2: r = 8, m = 64, q = 8 (twiddles from __constant__ TW512_TBL!)
    {
        unsigned int j = lt >> 3;
        unsigned int lane = lt & 7u;
        unsigned int sb = j * 64u + lane;
        v[0] = lds_load_raw(smem_raw, 4096u, swz4096(sb));
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            v[e] = c_mul(lds_load_raw(smem_raw, 4096u, swz4096(sb + e * 8u)), tw512(e * j, inv));
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + lt), v[e]); }
    __syncthreads();
    // Stage 3: r = 8, m = 512, q = 1 (tw_final[7 * 512])
    {
        unsigned int sb = lt * 8u;
        v[0] = lds_load_raw(smem_raw, 4096u, swz4096(sb));
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            Cplx w = tw_final[(e - 1u) * 512u + lt];
            if (inv) { w = c_conj(w); }
            v[e] = c_mul(lds_load_raw(smem_raw, 4096u, swz4096(sb + e)), w);
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + lt), v[e]); }
    __syncthreads();
}
#endif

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
