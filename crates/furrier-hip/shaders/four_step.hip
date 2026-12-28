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

#if defined(FURRIER_IS_F32) && defined(FURRIER_GFX12)
// RDNA 4 1-barrier Pass 1 & 2-barrier Pass 2 for N = 64, 128 (TILE_T=16, 128 thr, high-radix fft64/fft128 DPP!)
__device__ __forceinline__ void fft_fs_p1_64_dpp(const Cplx* src, Cplx* dst, const Cplx* twiddles, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int n2_len = p.n2;
    unsigned int base = b * (64u * n2_len);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n2_len) ? src[base + r * n2_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 64u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 64u + e * 8u + lt); }
    fft64_dpp_8x8(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n2_len) {
        unsigned int ob = base + col * 64u + lt;
        unsigned int tb = col * 64u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            Cplx w = twiddles[tb + e * 8u];
            if (inv) { w = c_conj(w); }
            dst[ob + e * 8u] = c_mul(v[e], w);
        }
    }
}

__device__ __forceinline__ void fft_fs_p2_64_dpp(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int k0 = blockIdx.x * 16u;
    unsigned int n1_len = p.n1;
    unsigned int base = b * (n1_len * 64u);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = k0 + c;
        Cplx val = (col < n1_len) ? src[base + r * n1_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 64u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 64u + e * 8u + lt); }
    fft64_dpp_8x8(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, c * 64u + e * 8u + lt, v[e]); }
    __syncthreads();
    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int cc = idx & 15u;
        unsigned int col = k0 + cc;
        if (col < n1_len) {
            Cplx val = lds_load(smem_raw, p_cap, cc * 64u + r);
            dst[base + r * n1_len + col] = do_scale ? c_scale(val, s) : val;
        }
    }
}

__device__ __forceinline__ void fft_fs_p1_128_dpp(const Cplx* src, Cplx* dst, const Cplx* twiddles, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int n2_len = p.n2;
    unsigned int base = b * (128u * n2_len);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 2048u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n2_len) ? src[base + r * n2_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 128u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 128u + e * 8u + lt); }
    fft128_dpp_16x8(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n2_len) {
        unsigned int ob = base + col * 128u;
        unsigned int tb = col * 128u;
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 8u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) {
                unsigned int k1 = e * 16u + j;
                Cplx w = twiddles[tb + k1];
                if (inv) { w = c_conj(w); }
                dst[ob + k1] = c_mul(v[u * 8u + e], w);
            }
        }
    }
}

__device__ __forceinline__ void fft_fs_p2_128_dpp(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int k0 = blockIdx.x * 16u;
    unsigned int n1_len = p.n1;
    unsigned int base = b * (n1_len * 128u);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 2048u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = k0 + c;
        Cplx val = (col < n1_len) ? src[base + r * n1_len + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 128u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 128u + e * 8u + lt); }
    fft128_dpp_16x8(v, lt, inv);
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 8u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            lds_store(smem_raw, p_cap, c * 128u + e * 16u + j, v[u * 8u + e]);
        }
    }
    __syncthreads();
    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int idx = tid; idx < 2048u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int cc = idx & 15u;
        unsigned int col = k0 + cc;
        if (col < n1_len) {
            Cplx val = lds_load(smem_raw, p_cap, cc * 128u + r);
            dst[base + r * n1_len + col] = do_scale ? c_scale(val, s) : val;
        }
    }
}

__device__ __forceinline__ void fft_3step_p1_64_dpp(
    const Cplx* src, Cplx* dst, const Cplx* tw_a, const Cplx* tw_b, ThreeStepP1Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n23 = p.n2 * p.n3;
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int base = b * (64u * n23);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n23) ? src[base + r * n23 + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 64u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 64u + e * 8u + lt); }
    fft64_dpp_8x8(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n23) {
        unsigned int i2 = col / p.n3;
        unsigned int i3 = col - i2 * p.n3;
        unsigned int ob = base + col * 64u + lt;
        unsigned int ta_b = i2 * 64u + lt;
        unsigned int tb_b = i3 * 64u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            Cplx w = c_mul(tw_a[ta_b + e * 8u], tw_b[tb_b + e * 8u]);
            if (inv) { w = c_conj(w); }
            dst[ob + e * 8u] = c_mul(v[e], w);
        }
    }
}

__device__ __forceinline__ void fft_3step_p1_128_dpp(
    const Cplx* src, Cplx* dst, const Cplx* tw_a, const Cplx* tw_b, ThreeStepP1Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n23 = p.n2 * p.n3;
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int base = b * (128u * n23);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 2048u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n23) ? src[base + r * n23 + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 128u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 128u + e * 8u + lt); }
    fft128_dpp_16x8(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n23) {
        unsigned int i2 = col / p.n3;
        unsigned int i3 = col - i2 * p.n3;
        unsigned int ob = base + col * 128u;
        unsigned int ta_b = i2 * 128u;
        unsigned int tb_b = i3 * 128u;
        #pragma unroll
        for (unsigned int u = 0u; u < 2u; ++u) {
            unsigned int j = u * 8u + lt;
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) {
                unsigned int k1 = e * 16u + j;
                Cplx w = c_mul(tw_a[ta_b + k1], tw_b[tb_b + k1]);
                if (inv) { w = c_conj(w); }
                dst[ob + k1] = c_mul(v[u * 8u + e], w);
            }
        }
    }
}

__device__ __forceinline__ void fft_3step_p2_64_dpp(
    const Cplx* src, Cplx* dst, const Cplx* tw_c, ThreeStepP2Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n31 = p.n3 * p.n1;
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int base = b * (64u * n31);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n31) ? src[base + r * n31 + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 64u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[8];
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 64u + e * 8u + lt); }
    fft64_dpp_8x8(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, c * 64u + e * 8u + lt, v[e]); }
    __syncthreads();
    #pragma unroll
    for (unsigned int idx = tid; idx < 1024u; idx += 128u) {
        unsigned int k2 = idx >> 4;
        unsigned int cc = idx & 15u;
        unsigned int col = c0 + cc;
        if (col < n31) {
            unsigned int i3 = col / p.n1;
            unsigned int k1 = col - i3 * p.n1;
            Cplx w = tw_c[i3 * 64u + k2];
            if (inv) { w = c_conj(w); }
            dst[base + (i3 * 64u + k2) * p.n1 + k1] = c_mul(lds_load(smem_raw, p_cap, cc * 64u + k2), w);
        }
    }
}

__device__ __forceinline__ void fft_3step_p2_128_dpp(
    const Cplx* src, Cplx* dst, const Cplx* tw_c, ThreeStepP2Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n31 = p.n3 * p.n1;
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int base = b * (128u * n31);
    unsigned int tid = threadIdx.x;
    unsigned int p_cap = p.p_cap;
    #pragma unroll
    for (unsigned int idx = tid; idx < 2048u; idx += 128u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n31) ? src[base + r * n31 + col] : c_zero();
        lds_store(smem_raw, p_cap, c * 128u + r, val);
    }
    __syncthreads();
    unsigned int c = tid >> 3;
    unsigned int lt = tid & 7u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, c * 128u + e * 8u + lt); }
    fft128_dpp_16x8(v, lt, inv);
    #pragma unroll
    for (unsigned int u = 0u; u < 2u; ++u) {
        unsigned int j = u * 8u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 8u; ++e) {
            lds_store(smem_raw, p_cap, c * 128u + e * 16u + j, v[u * 8u + e]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int idx = tid; idx < 2048u; idx += 128u) {
        unsigned int k2 = idx >> 4;
        unsigned int cc = idx & 15u;
        unsigned int col = c0 + cc;
        if (col < n31) {
            unsigned int i3 = col / p.n1;
            unsigned int k1 = col - i3 * p.n1;
            Cplx w = tw_c[i3 * 128u + k2];
            if (inv) { w = c_conj(w); }
            dst[base + (i3 * 128u + k2) * p.n1 + k1] = c_mul(lds_load(smem_raw, p_cap, cc * 128u + k2), w);
        }
    }
}

// RDNA 4 1-barrier Pass 1 & 2-barrier Pass 2 with exact-32 KiB / exact-64 KiB 128B-coalesced tiles (N=256, 512)!
__device__ __forceinline__ void fft_fs_p1_256_dpp(const Cplx* src, Cplx* dst, const Cplx* twiddles, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int n2_len = p.n2;
    unsigned int base = b * (256u * n2_len);
    unsigned int tid = threadIdx.x;
    #pragma unroll
    for (unsigned int idx = tid; idx < 4096u; idx += 256u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n2_len) ? src[base + r * n2_len + col] : c_zero();
        lds_store_raw(smem_raw, 4096u, swz_16x256(c, r), val);
    }
    __syncthreads();
    unsigned int c = tid >> 4;
    unsigned int lt = tid & 15u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        v[e] = lds_load_raw(smem_raw, 4096u, swz_16x256(c, e * 16u + lt));
    }
    fft256_dpp_16x16(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n2_len) {
        unsigned int ob = base + col * 256u + lt;
        unsigned int tb = col * 256u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) {
            Cplx w = twiddles[tb + e * 16u];
            if (inv) { w = c_conj(w); }
            dst[ob + e * 16u] = c_mul(v[e], w);
        }
    }
}

__device__ __forceinline__ void fft_fs_p2_256_dpp(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int k0 = blockIdx.x * 16u;
    unsigned int n1_len = p.n1;
    unsigned int base = b * (n1_len * 256u);
    unsigned int tid = threadIdx.x;
    #pragma unroll
    for (unsigned int idx = tid; idx < 4096u; idx += 256u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = k0 + c;
        Cplx val = (col < n1_len) ? src[base + r * n1_len + col] : c_zero();
        lds_store_raw(smem_raw, 4096u, swz_16x256(c, r), val);
    }
    __syncthreads();
    unsigned int c = tid >> 4;
    unsigned int lt = tid & 15u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        v[e] = lds_load_raw(smem_raw, 4096u, swz_16x256(c, e * 16u + lt));
    }
    fft256_dpp_16x16(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        lds_store_raw(smem_raw, 4096u, swz_16x256(c, e * 16u + lt), v[e]);
    }
    __syncthreads();
    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int idx = tid; idx < 4096u; idx += 256u) {
        unsigned int r = idx >> 4;
        unsigned int cc = idx & 15u;
        unsigned int col = k0 + cc;
        if (col < n1_len) {
            Cplx val = lds_load_raw(smem_raw, 4096u, swz_16x256(cc, r));
            dst[base + r * n1_len + col] = do_scale ? c_scale(val, s) : val;
        }
    }
}

__device__ __forceinline__ void fft_fs_p1_512_dpp(const Cplx* src, Cplx* dst, const Cplx* twiddles, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int n2_len = p.n2;
    unsigned int base = b * (512u * n2_len);
    unsigned int tid = threadIdx.x;
    #pragma unroll
    for (unsigned int idx = tid; idx < 8192u; idx += 512u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n2_len) ? src[base + r * n2_len + col] : c_zero();
        lds_store_raw(smem_raw, 8192u, swz_16x512(c, r), val);
    }
    __syncthreads();
    unsigned int c = tid >> 5;
    unsigned int lt = tid & 31u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        v[e] = lds_load_raw(smem_raw, 8192u, swz_16x512(c, e * 32u + lt));
    }
    fft512_dpp_wave32(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n2_len) {
        unsigned int ob = base + col * 512u + lt;
        unsigned int tb = col * 512u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) {
            Cplx w = twiddles[tb + e * 32u];
            if (inv) { w = c_conj(w); }
            dst[ob + e * 32u] = c_mul(v[e], w);
        }
    }
}

__device__ __forceinline__ void fft_fs_p2_512_dpp(const Cplx* src, Cplx* dst, FourStepPassParams p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int k0 = blockIdx.x * 16u;
    unsigned int n1_len = p.n1;
    unsigned int base = b * (n1_len * 512u);
    unsigned int tid = threadIdx.x;
    #pragma unroll
    for (unsigned int idx = tid; idx < 8192u; idx += 512u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = k0 + c;
        Cplx val = (col < n1_len) ? src[base + r * n1_len + col] : c_zero();
        lds_store_raw(smem_raw, 8192u, swz_16x512(c, r), val);
    }
    __syncthreads();
    unsigned int c = tid >> 5;
    unsigned int lt = tid & 31u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        v[e] = lds_load_raw(smem_raw, 8192u, swz_16x512(c, e * 32u + lt));
    }
    fft512_dpp_wave32(v, lt, inv);
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        lds_store_raw(smem_raw, 8192u, swz_16x512(c, e * 32u + lt), v[e]);
    }
    __syncthreads();
    bool do_scale = (p.need_scale != 0u);
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int idx = tid; idx < 8192u; idx += 512u) {
        unsigned int r = idx >> 4;
        unsigned int cc = idx & 15u;
        unsigned int col = k0 + cc;
        if (col < n1_len) {
            Cplx val = lds_load_raw(smem_raw, 8192u, swz_16x512(cc, r));
            dst[base + r * n1_len + col] = do_scale ? c_scale(val, s) : val;
        }
    }
}

__device__ __forceinline__ void fft_3step_p1_256_dpp(
    const Cplx* src, Cplx* dst, const Cplx* tw_a, const Cplx* tw_b, ThreeStepP1Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int b = blockIdx.y;
    if (b >= p.batch) { return; }
    unsigned int n23 = p.n2 * p.n3;
    unsigned int c0 = blockIdx.x * 16u;
    unsigned int base = b * (256u * n23);
    unsigned int tid = threadIdx.x;
    #pragma unroll
    for (unsigned int idx = tid; idx < 4096u; idx += 256u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        unsigned int col = c0 + c;
        Cplx val = (col < n23) ? src[base + r * n23 + col] : c_zero();
        lds_store_raw(smem_raw, 4096u, swz_16x256(c, r), val);
    }
    __syncthreads();
    unsigned int c = tid >> 4;
    unsigned int lt = tid & 15u;
    bool inv = (p.inverse != 0u);
    Cplx v[16];
    #pragma unroll
    for (unsigned int e = 0u; e < 16u; ++e) {
        v[e] = lds_load_raw(smem_raw, 4096u, swz_16x256(c, e * 16u + lt));
    }
    fft256_dpp_16x16(v, lt, inv);
    unsigned int col = c0 + c;
    if (col < n23) {
        unsigned int i2 = col / p.n3;
        unsigned int i3 = col - i2 * p.n3;
        unsigned int ob = base + col * 256u + lt;
        unsigned int ta_b = i2 * 256u + lt;
        unsigned int tb_b = i3 * 256u + lt;
        #pragma unroll
        for (unsigned int e = 0u; e < 16u; ++e) {
            Cplx w = c_mul(tw_a[ta_b + e * 16u], tw_b[tb_b + e * 16u]);
            if (inv) { w = c_conj(w); }
            dst[ob + e * 16u] = c_mul(v[e], w);
        }
    }
}
#endif

#ifdef FURRIER_IS_F32
#ifdef FURRIER_GFX12
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_64(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p)  { fft_fs_p1_64_dpp(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p1_128(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_p1_128_dpp(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p1_256(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_p1_256_dpp(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(512) void fft_fs_p1_512(const Cplx* s, Cplx* d, const Cplx* tw, FourStepPassParams p) { fft_fs_p1_512_dpp(s, d, tw, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p2_32(const Cplx* s, Cplx* d, FourStepPassParams p)  { fft_fs_pass2_impl<32u, 32u, 8u, 256u>(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_64(const Cplx* s, Cplx* d, FourStepPassParams p)  { fft_fs_p2_64_dpp(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_fs_p2_128(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_p2_128_dpp(s, d, p); }
extern "C" __global__ __launch_bounds__(256) void fft_fs_p2_256(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_p2_256_dpp(s, d, p); }
extern "C" __global__ __launch_bounds__(512) void fft_fs_p2_512(const Cplx* s, Cplx* d, FourStepPassParams p) { fft_fs_p2_512_dpp(s, d, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_64(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p)  { fft_3step_p1_64_dpp(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p1_128(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p) { fft_3step_p1_128_dpp(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(256) void fft_3step_p1_256(const Cplx* s, Cplx* d, const Cplx* ta, const Cplx* tb, ThreeStepP1Params p) { fft_3step_p1_256_dpp(s, d, ta, tb, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p2_64(const Cplx* s, Cplx* d, const Cplx* tc, ThreeStepP2Params p)  { fft_3step_p2_64_dpp(s, d, tc, p); }
extern "C" __global__ __launch_bounds__(128) void fft_3step_p2_128(const Cplx* s, Cplx* d, const Cplx* tc, ThreeStepP2Params p) { fft_3step_p2_128_dpp(s, d, tc, p); }
#else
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
#endif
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
