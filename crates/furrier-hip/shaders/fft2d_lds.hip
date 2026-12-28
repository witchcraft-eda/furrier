// ---- Single-pass 2D LDS FFT (32x32 all precisions, 64x64 FP32 -> 1 kernel launch, 0 scratch!) ----

extern "C" __global__ __launch_bounds__(256)
void fft_2d_lds_32x32(Cplx* data, Fft2dLdsParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int base = bid * 1024u;
    bool inv = (p.inverse != 0u);
#ifdef FURRIER_GFX12
    // Only 2 barriers total + 2x-ILP branchless wave32_fft32_x2 + 0-conflict swz_32x32!
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    Cplx w32, w8;
    wave32_fft32_twiddles(lane, inv, &w32, &w8);
    Cplx rbuf[4];
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        rbuf[u] = data[base + (u * 8u + wid) * 32u + lane];
    }
    wave32_fft32_x2(&rbuf[0], &rbuf[1], w32, w8, inv);
    wave32_fft32_x2(&rbuf[2], &rbuf[3], w32, w8, inv);
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        lds_store_raw(smem_raw, 1024u, swz_32x32(u * 8u + wid, lane), rbuf[u]);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        rbuf[u] = lds_load_raw(smem_raw, 1024u, swz_32x32(lane, u * 8u + wid));
    }
    wave32_fft32_x2(&rbuf[0], &rbuf[1], w32, w8, inv);
    wave32_fft32_x2(&rbuf[2], &rbuf[3], w32, w8, inv);
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        lds_store_raw(smem_raw, 1024u, swz_32x32(lane, u * 8u + wid), rbuf[u]);
    }
    __syncthreads();
    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int u = 0u; u < 4u; ++u) {
        unsigned int r = u * 8u + wid;
        Cplx v = lds_load_raw(smem_raw, 1024u, swz_32x32(r, lane));
        data[base + r * 32u + lane] = do_scale ? c_scale(v, s) : v;
    }
#else
    unsigned int group = tid >> 3;
    unsigned int lt = tid & 7u;
    unsigned int p_cap = p.p_cap;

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
#endif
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

#ifdef FURRIER_GFX12
    // Only 2 barriers total (down from 9!) via zero-LDS 8x8 Row-DPP rows + cols!
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) {
        v[e] = data[base + group * 64u + e * 8u + lt];
    }
    fft64_dpp_8x8(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) {
        lds_store(smem_raw, p_cap, group * 64u + e * 8u + lt, v[e]);
    }
    __syncthreads();

    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) {
        v[e] = lds_load(smem_raw, p_cap, (e * 8u + lt) * 64u + group);
    }
    fft64_dpp_8x8(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) {
        lds_store(smem_raw, p_cap, (e * 8u + lt) * 64u + group, v[e]);
    }
    __syncthreads();

    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int i = tid; i < 4096u; i += 512u) {
        Cplx val = lds_load(smem_raw, p_cap, i);
        data[base + i] = do_scale ? c_scale(val, s) : val;
    }
#else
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
#endif
}
#endif
