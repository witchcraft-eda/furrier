// ---- Zero-shuffle Stockham / Coalesced Wave32 1D FFT kernels (N = 32..4096) with __launch_bounds__ ----

extern "C" __global__ __launch_bounds__(256)
void fft_w32_32(Cplx* data, Wave32FftParams p) {
    unsigned int wid = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    bool inv = (p.inverse != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    unsigned int waves_per_blk = blockDim.x >> 5;
    unsigned int bid = blockIdx.x * waves_per_blk + wid;
    if (bid >= p.batch) { return; }
    unsigned int idx = bid * 32u + lane;
    Cplx x = wave32_fft32(data[idx], inv);
    data[idx] = c_scale(x, s);
}

// N = 64: RDNA 4 FP32 uses ZERO-LDS high-radix fft64_dpp_8x8 (32 FFTs / 256-thr blk, 1 twiddle load!);
// DS/FP64/non-gfx12 uses 8 x 8 Stockham LDS.
#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_64(Cplx* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
#if defined(FURRIER_GFX12) && defined(FURRIER_IS_F32)
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 32u + fid;
    Cplx v[8];
    if (bid < p.batch) {
        unsigned int base = bid * 64u;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 8u + lt]; }
    } else {
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { v[e] = c_zero(); }
    }
    fft64_dpp_8x8(v, lt, inv);
    if (bid < p.batch) {
        unsigned int base = bid * 64u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 8u + lt] = c_scale(v[e], s); }
    }
#else
    extern __shared__ unsigned char smem_raw[];
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int ffts_per_blk = blockDim.x >> 3;
    unsigned int bid = blockIdx.x * ffts_per_blk + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * 64u;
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
#endif
}

// N = 128: FP32 on gfx12 uses ZERO-LDS high-radix fft128_dpp_16x8 (32 FFTs / 256-thr blk, register twiddles!);
// DS/FP64 uses 2x-ILP VOPD 8x4x4!
#if defined(FURRIER_IS_F32) && defined(FURRIER_GFX12)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_128(Cplx* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_IS_F32
#ifdef FURRIER_GFX12
    unsigned int fid = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int bid = blockIdx.x * 32u + fid;
    Cplx v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 8u + lt]; }
    } else {
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = c_zero(); }
    }
    fft128_dpp_16x8(v, lt, inv);
    if (bid < p.batch) {
        unsigned int base = bid * 128u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 8u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) {
                data[base + e * 16u + j] = c_scale(v[u * 8u + e], s);
            }
        }
    }
#else
    extern __shared__ unsigned char smem_raw[];
    unsigned int p_cap = p.p_cap;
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
#endif
#else
    extern __shared__ unsigned char smem_raw[];
    unsigned int p_cap = p.p_cap;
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
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 16u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 32u + j] = c_scale(v[u * 4u + e], s); }
        }
    }
#endif
}

// N = 256: FP32 on gfx12 uses ZERO-LDS high-radix fft256_dpp_16x16 (16 FFTs / 256-thr blk, 1 twiddle load!);
// DS/FP64 uses 2x-ILP VOPD 8x8x4!
#if defined(FURRIER_IS_F32) && defined(FURRIER_GFX12)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_256(Cplx* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_IS_F32
#ifdef FURRIER_GFX12
    unsigned int fid = tid >> 4;
    unsigned int lt = tid & 15u;
    unsigned int bid = blockIdx.x * 16u + fid;
    Cplx v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 16u + lt]; }
    } else {
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = c_zero(); }
    }
    fft256_dpp_16x16(v, lt, inv);
    if (bid < p.batch) {
        unsigned int base = bid * 256u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 16u + lt] = c_scale(v[e], s); }
    }
#else
    extern __shared__ unsigned char smem_raw[];
    unsigned int p_cap = p.p_cap;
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
#endif
#else
    extern __shared__ unsigned char smem_raw[];
    unsigned int p_cap = p.p_cap;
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
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 32u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 64u + j] = c_scale(v[u * 4u + e], s); }
        }
    }
#endif
}

// N = 512: FP32 on gfx12 uses ZERO-LDS wave32 16x2x16 DPP (8 FFTs / 256-thr blk, 100% 256B coalesced!);
// DS/FP64/non-gfx12 uses 8 x 8 x 8 with __constant__ TW512_TBL.
#ifdef FURRIER_IS_F32
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_512(Cplx* data, Wave32FftParams p) {
    unsigned int tid = threadIdx.x;
    bool inv = (p.inverse != 0u);
#if defined(FURRIER_IS_F32) && defined(FURRIER_GFX12)
    unsigned int fid = tid >> 5;
    unsigned int lt = tid & 31u;
    unsigned int bid = blockIdx.x * 8u + fid;
    Cplx v[16];
    if (bid < p.batch) {
        unsigned int base = bid * 512u;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 32u + lt]; }
    } else {
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = c_zero(); }
    }
    fft512_dpp_wave32(v, lt, inv);
    if (bid < p.batch) {
        unsigned int base = bid * 512u;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { data[base + e * 32u + lt] = c_scale(v[e], s); }
    }
#else
    extern __shared__ unsigned char smem_raw[];
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int ffts_per_blk = blockDim.x >> 6;
    unsigned int bid = blockIdx.x * ffts_per_blk + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * 512u;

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
#endif
}

// N = 1024: FP32 on gfx12 uses 16x64 (bfly16 + fft64_dpp_8x8, exact 32 KiB 0-conflict swz_16x64,
// 4 FFTs / 256-thr blk = 2 WGs/CU, 1 twiddle load + recurrence!); DS/FP64 uses 2x-ILP VOPD 8x8x4x4!
#if defined(FURRIER_IS_F32) && defined(FURRIER_GFX12)
extern "C" __global__ __launch_bounds__(256)
#else
extern "C" __global__ __launch_bounds__(128)
#endif
void fft_w32_1024(Cplx* data, const Cplx* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_IS_F32
#ifdef FURRIER_GFX12
    unsigned int fid = tid >> 6;
    unsigned int lt = tid & 63u;
    unsigned int bid = blockIdx.x * 4u + fid;
    unsigned int w_off = fid * 1024u;
    if (bid < p.batch) {
        unsigned int base = bid * 1024u;
        Cplx v[16];
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) { v[e] = data[base + e * 64u + lt]; }
        bfly16(v, inv);
        Cplx w1 = tw_final[lt];
        if (inv) { w1 = c_conj(w1); }
        apply_tw16_recurrence(v, w1);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) {
            lds_store_raw(smem_raw, 4096u, w_off + swz_16x64(e, lt), v[e]);
        }
    }
    __syncthreads();
    unsigned int g = lt >> 3;
    unsigned int lane8 = lt & 7u;
    Cplx z0[8], z1[8];
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) {
            z0[k] = lds_load_raw(smem_raw, 4096u, w_off + swz_16x64(g, k * 8u + lane8));
            z1[k] = lds_load_raw(smem_raw, 4096u, w_off + swz_16x64(8u + g, k * 8u + lane8));
        }
    } else {
        #pragma unroll
        for (unsigned int k = 0u; k < 8u; ++k) { z0[k] = c_zero(); z1[k] = c_zero(); }
    }
    fft64_dpp_8x8(z0, lane8, inv);
    fft64_dpp_8x8(z1, lane8, inv);
    __syncthreads();
    if (bid < p.batch) {
        #pragma unroll
        for (unsigned int m2 = 0u; m2 < 8u; ++m2) {
            unsigned int k2 = m2 * 8u + lane8;
            unsigned int x_row = k2 >> 2;
            unsigned int x_col0 = ((k2 & 3u) << 4) | g;
            unsigned int x_col1 = x_col0 | 8u;
            lds_store_raw(smem_raw, 4096u, w_off + swz_16x64(x_row, x_col0), z0[m2]);
            lds_store_raw(smem_raw, 4096u, w_off + swz_16x64(x_row, x_col1), z1[m2]);
        }
    }
    __syncthreads();
    if (bid < p.batch) {
        unsigned int base = bid * 1024u;
        RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) {
            Cplx out_v = lds_load_raw(smem_raw, 4096u, w_off + swz_16x64(e, lt));
            data[base + e * 64u + lt] = c_scale(out_v, sc);
        }
    }
#else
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
#endif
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
    {
        unsigned int idx0 = tid;
        unsigned int j0 = idx0 >> 2;
        unsigned int sb0 = j0 * 16u + (idx0 & 3u);
        unsigned int idx1 = 128u + tid;
        unsigned int j1 = idx1 >> 2;
        unsigned int sb1 = j1 * 16u + (idx1 & 3u);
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
        unsigned int idx = u * 128u + tid;
        #pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, e * 256u + idx, v[u * 4u + e]); }
    }
    __syncthreads();
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    {
        unsigned int j0 = tid;
        unsigned int sb0 = j0 * 4u;
        unsigned int j1 = 128u + tid;
        unsigned int sb1 = j1 * 4u;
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
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 128u + tid;
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 256u + j] = c_scale(v[u * 4u + e], s); }
        }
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
    {
        unsigned int j0 = tid;
        unsigned int sb0 = j0 * 4u;
        unsigned int j1 = 256u + tid;
        unsigned int sb1 = j1 * 4u;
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
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 256u + tid;
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { data[base + e * 512u + j] = c_scale(v[u * 4u + e], s); }
        }
    }
#endif
}

#ifndef FURRIER_IS_F32
// N = 4096 DS/FP64 single-pass in exact 64 KiB 0-conflict swz4096 SoA LDS: 8 x 8 x 8 x 8 (1 FFT / 512-thr blk, 0 scratch!)
extern "C" __global__ __launch_bounds__(512)
void fft_w32_4096(Cplx* data, const Cplx* tw_final, Wave32FftParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int base = bid * 4096u;
    bool inv = (p.inverse != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);

    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = data[base + e * 512u + tid]; }
    bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + tid), v[e]); }
    __syncthreads();
    // Stage 1: r = 8, m = 8, q = 64 (twiddles from __constant__ TW512_TBL!)
    {
        unsigned int j = tid >> 6;
        unsigned int lane = tid & 63u;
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
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + tid), v[e]); }
    __syncthreads();
    // Stage 2: r = 8, m = 64, q = 8 (twiddles from __constant__ TW512_TBL!)
    {
        unsigned int j = tid >> 3;
        unsigned int lane = tid & 7u;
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
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store_raw(smem_raw, 4096u, swz4096(e * 512u + tid), v[e]); }
    __syncthreads();
    // Stage 3: r = 8, m = 512, q = 1 (tw_final[7 * 512])
    {
        unsigned int sb = tid * 8u;
        v[0] = lds_load_raw(smem_raw, 4096u, swz4096(sb));
        #pragma unroll
        for (unsigned int e = 1u; e < 8u; ++e) {
            Cplx w = tw_final[(e - 1u) * 512u + tid];
            if (inv) { w = c_conj(w); }
            v[e] = c_mul(lds_load_raw(smem_raw, 4096u, swz4096(sb + e)), w);
        }
        bfly8(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], inv, v);
    }
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { data[base + e * 512u + tid] = c_scale(v[e], s); }
}
#endif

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
