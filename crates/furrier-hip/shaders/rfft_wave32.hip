// ---- Fused single-pass even RFFT / IRFFT using zero-shuffle Stockham LDS (H = 32..4096) ----

template<unsigned int H>
__device__ __forceinline__ void stockham_lds_dispatch(
    unsigned char* smem_raw, unsigned int p_cap, unsigned int w_off, unsigned int lt,
    const Cplx* fft_tw, bool inv)
{
    if constexpr (H == 32u) {
        stockham_lds_32(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 64u) {
        stockham_lds_64(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 128u) {
        stockham_lds_128(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 256u) {
        stockham_lds_256(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 512u) {
        stockham_lds_512(smem_raw, p_cap, w_off, lt, inv);
    } else if constexpr (H == 1024u) {
        stockham_lds_1024(smem_raw, p_cap, w_off, lt, fft_tw, inv);
    } else if constexpr (H == 2048u) {
        stockham_lds_2048(smem_raw, p_cap, w_off, lt, fft_tw, inv);
    }
#ifdef FURRIER_IS_F32
    else if constexpr (H == 4096u) {
        stockham_lds_4096(smem_raw, p_cap, w_off, lt, fft_tw, inv);
    }
#endif
}

template<unsigned int H, unsigned int THRS_PER_FFT, unsigned int FFTS_PER_BLK>
__device__ __forceinline__ void rfft_even_stockham_entry(
    const Cplx* real_as_cplx,
    Cplx* spec_out,
    const Cplx* fft_twiddles,
    const Cplx* half_twiddles,
    RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    unsigned int bid = blockIdx.x * FFTS_PER_BLK + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * H;

    if (bid < p.batch) {
        unsigned int in_base = bid * H;
        #pragma unroll
        for (unsigned int i = lt; i < H; i += THRS_PER_FFT) {
            lds_store(smem_raw, p_cap, w_off + i, real_as_cplx[in_base + i]);
        }
    }
    __syncthreads();

    stockham_lds_dispatch<H>(smem_raw, p_cap, w_off, lt, fft_twiddles, false);

    if (bid < p.batch) {
        unsigned int out_base = bid * (H + 1u);
        RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
        #pragma unroll
        for (unsigned int k = lt; k <= H; k += THRS_PER_FFT) {
            if (k == 0u) {
                Cplx z0 = lds_load(smem_raw, p_cap, w_off);
                spec_out[out_base] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
            } else if (k == H) {
                Cplx z0 = lds_load(smem_raw, p_cap, w_off);
                spec_out[out_base + H] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
            } else {
                Cplx a = lds_load(smem_raw, p_cap, w_off + k);
                Cplx bval = c_conj(lds_load(smem_raw, p_cap, w_off + (H - k)));
                Cplx even_part = c_scale(c_add(a, bval), half_v);
                RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
                RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
                Cplx odd_part = c_make(odd_re, odd_im);
                spec_out[out_base + k] = c_add(even_part, c_mul(odd_part, half_twiddles[k]));
            }
        }
    }
}

template<unsigned int H, unsigned int THRS_PER_FFT, unsigned int FFTS_PER_BLK>
__device__ __forceinline__ void irfft_even_stockham_entry(
    const Cplx* spec_in,
    Cplx* real_as_cplx_out,
    const Cplx* fft_twiddles,
    const Cplx* half_twiddles,
    RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int fid = tid / THRS_PER_FFT;
    unsigned int lt = tid - fid * THRS_PER_FFT;
    unsigned int bid = blockIdx.x * FFTS_PER_BLK + fid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = fid * H;

    if (bid < p.batch) {
        unsigned int sbase = bid * (H + 1u);
        #pragma unroll
        for (unsigned int k = lt; k < H; k += THRS_PER_FFT) {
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
            lds_store(smem_raw, p_cap, w_off + k, z);
        }
    }
    __syncthreads();

    stockham_lds_dispatch<H>(smem_raw, p_cap, w_off, lt, fft_twiddles, true);

    if (bid < p.batch) {
        unsigned int obase = bid * H;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        #pragma unroll
        for (unsigned int i = lt; i < H; i += THRS_PER_FFT) {
            real_as_cplx_out[obase + i] = c_scale(lds_load(smem_raw, p_cap, w_off + i), s);
        }
    }
}

#ifdef FURRIER_IS_F32
#ifdef FURRIER_GFX12
// RDNA 4 1-barrier fused wave32 RFFT/IRFFT for H = 32, 64, 128, 256, 512 (ZERO first LDS trip!)
template<unsigned int H, unsigned int FFTS_PER_BLK>
__device__ __forceinline__ void rfft_even_w32_dpp_entry(
    const Cplx* real_as_cplx, Cplx* spec_out, const Cplx* half_twiddles, RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int bid = blockIdx.x * FFTS_PER_BLK + wid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = wid * H;

    if (bid < p.batch) {
        unsigned int in_base = bid * H;
        if constexpr (H == 32u) {
            Cplx x = wave32_fft32(real_as_cplx[in_base + lane], false);
            lds_store(smem_raw, p_cap, w_off + lane, x);
        } else if constexpr (H == 64u) {
            Cplx w32, w8;
            wave32_fft32_twiddles(lane, false, &w32, &w8);
            Cplx v[2];
            v[0] = real_as_cplx[in_base + lane];
            v[1] = real_as_cplx[in_base + 32u + lane];
            wave32_fft64_dif(v, lane, w32, w8, false);
            lds_store(smem_raw, p_cap, w_off + 2u * lane,      v[0]);
            lds_store(smem_raw, p_cap, w_off + 2u * lane + 1u, v[1]);
        } else if constexpr (H == 128u) {
            Cplx w32, w8;
            wave32_fft32_twiddles(lane, false, &w32, &w8);
            Cplx v[4];
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { v[e] = real_as_cplx[in_base + e * 32u + lane]; }
            wave32_fft128_dif(v, lane, w32, w8, false);
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { lds_store(smem_raw, p_cap, w_off + 4u * lane + e, v[e]); }
        } else if constexpr (H == 256u) {
            Cplx w32, w8;
            wave32_fft32_twiddles(lane, false, &w32, &w8);
            Cplx v[8];
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { v[e] = real_as_cplx[in_base + e * 32u + lane]; }
            wave32_fft256_dif(v, lane, w32, w8, false);
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { lds_store(smem_raw, p_cap, w_off + 8u * lane + e, v[e]); }
        } else if constexpr (H == 512u) {
            Cplx v[16];
            #pragma unroll
            for (unsigned int e = 0u; e < 16u; ++e) { v[e] = real_as_cplx[in_base + e * 32u + lane]; }
            fft512_dpp_wave32(v, lane, false);
            #pragma unroll
            for (unsigned int e = 0u; e < 16u; ++e) { lds_store(smem_raw, p_cap, w_off + e * 32u + lane, v[e]); }
        }
    }
    __syncthreads();

    if (bid < p.batch) {
        unsigned int out_base = bid * (H + 1u);
        RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
        #pragma unroll
        for (unsigned int k = lane; k <= H; k += 32u) {
            if (k == 0u) {
                Cplx z0 = lds_load(smem_raw, p_cap, w_off);
                spec_out[out_base] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
            } else if (k == H) {
                Cplx z0 = lds_load(smem_raw, p_cap, w_off);
                spec_out[out_base + H] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
            } else {
                Cplx a = lds_load(smem_raw, p_cap, w_off + k);
                Cplx bval = c_conj(lds_load(smem_raw, p_cap, w_off + (H - k)));
                Cplx even_part = c_scale(c_add(a, bval), half_v);
                RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
                RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
                Cplx odd_part = c_make(odd_re, odd_im);
                spec_out[out_base + k] = c_add(even_part, c_mul(odd_part, half_twiddles[k]));
            }
        }
    }
}

template<unsigned int H, unsigned int FFTS_PER_BLK>
__device__ __forceinline__ void irfft_even_w32_dpp_entry(
    const Cplx* spec_in, Cplx* real_as_cplx_out, const Cplx* half_twiddles, RfftWave32Params p)
{
    extern __shared__ unsigned char smem_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int wid = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int bid = blockIdx.x * FFTS_PER_BLK + wid;
    unsigned int p_cap = p.p_cap;
    unsigned int w_off = wid * H;

    if (bid < p.batch) {
        unsigned int sbase = bid * (H + 1u);
        #pragma unroll
        for (unsigned int k = lane; k < H; k += 32u) {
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
            lds_store(smem_raw, p_cap, w_off + k, z);
        }
    }
    __syncthreads();

    if (bid < p.batch) {
        unsigned int obase = bid * H;
        RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
        if constexpr (H == 32u) {
            Cplx x = wave32_fft32(lds_load(smem_raw, p_cap, w_off + lane), true);
            real_as_cplx_out[obase + lane] = c_scale(x, s);
        } else if constexpr (H == 64u) {
            Cplx w32, w8;
            wave32_fft32_twiddles(lane, true, &w32, &w8);
            Cplx v[2];
            v[0] = lds_load(smem_raw, p_cap, w_off + lane);
            v[1] = lds_load(smem_raw, p_cap, w_off + 32u + lane);
            wave32_fft64_dif(v, lane, w32, w8, true);
            Cplx y0 = c_scale(v[0], s), y1 = c_scale(v[1], s);
            reinterpret_cast<float4*>(real_as_cplx_out + obase)[lane] = make_float4(y0.x, y0.y, y1.x, y1.y);
        } else if constexpr (H == 128u) {
            Cplx w32, w8;
            wave32_fft32_twiddles(lane, true, &w32, &w8);
            Cplx v[4];
            #pragma unroll
            for (unsigned int e = 0u; e < 4u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 32u + lane); }
            wave32_fft128_dif(v, lane, w32, w8, true);
            float4* out4 = reinterpret_cast<float4*>(real_as_cplx_out + obase);
            Cplx y0 = c_scale(v[0], s), y1 = c_scale(v[1], s), y2 = c_scale(v[2], s), y3 = c_scale(v[3], s);
            out4[2u * lane]      = make_float4(y0.x, y0.y, y1.x, y1.y);
            out4[2u * lane + 1u] = make_float4(y2.x, y2.y, y3.x, y3.y);
        } else if constexpr (H == 256u) {
            Cplx w32, w8;
            wave32_fft32_twiddles(lane, true, &w32, &w8);
            Cplx v[8];
            #pragma unroll
            for (unsigned int e = 0u; e < 8u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 32u + lane); }
            wave32_fft256_dif(v, lane, w32, w8, true);
            float4* out4 = reinterpret_cast<float4*>(real_as_cplx_out + obase);
            #pragma unroll
            for (unsigned int u = 0u; u < 4u; ++u) {
                Cplx ya = c_scale(v[2u * u], s), yb = c_scale(v[2u * u + 1u], s);
                out4[4u * lane + u] = make_float4(ya.x, ya.y, yb.x, yb.y);
            }
        } else if constexpr (H == 512u) {
            Cplx v[16];
            #pragma unroll
            for (unsigned int e = 0u; e < 16u; ++e) { v[e] = lds_load(smem_raw, p_cap, w_off + e * 32u + lane); }
            fft512_dpp_wave32(v, lane, true);
            #pragma unroll
            for (unsigned int e = 0u; e < 16u; ++e) { real_as_cplx_out[obase + e * 32u + lane] = c_scale(v[e], s); }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_32(const Cplx* r, Cplx* s, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p)  { rfft_even_w32_dpp_entry<32u, 8u>(r, s, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_64(const Cplx* r, Cplx* s, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p)  { rfft_even_w32_dpp_entry<64u, 8u>(r, s, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_128(const Cplx* r, Cplx* s, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p) { rfft_even_w32_dpp_entry<128u, 8u>(r, s, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_256(const Cplx* r, Cplx* s, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p) { rfft_even_w32_dpp_entry<256u, 8u>(r, s, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_512(const Cplx* r, Cplx* s, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p) { rfft_even_w32_dpp_entry<512u, 4u>(r, s, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_1024(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<1024u, 64u, 2u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_2048(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<2048u, 128u, 1u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_4096(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<4096u, 256u, 1u>(r, s, f, h, p); }

extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_32(const Cplx* s, Cplx* r, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p)  { irfft_even_w32_dpp_entry<32u, 8u>(s, r, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_64(const Cplx* s, Cplx* r, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p)  { irfft_even_w32_dpp_entry<64u, 8u>(s, r, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_128(const Cplx* s, Cplx* r, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p) { irfft_even_w32_dpp_entry<128u, 8u>(s, r, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_256(const Cplx* s, Cplx* r, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p) { irfft_even_w32_dpp_entry<256u, 8u>(s, r, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_512(const Cplx* s, Cplx* r, const Cplx* /*f*/, const Cplx* h, RfftWave32Params p) { irfft_even_w32_dpp_entry<512u, 4u>(s, r, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_1024(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<1024u, 64u, 2u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_2048(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<2048u, 128u, 1u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_4096(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<4096u, 256u, 1u>(s, r, f, h, p); }
#else
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_32(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<32u, 8u, 32u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_64(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<64u, 8u, 32u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_128(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<128u, 8u, 16u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_256(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<256u, 16u, 8u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_512(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<512u, 64u, 4u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_1024(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<1024u, 64u, 2u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_2048(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<2048u, 128u, 1u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_4096(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<4096u, 256u, 1u>(r, s, f, h, p); }

extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_32(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<32u, 8u, 32u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_64(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<64u, 8u, 32u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_128(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<128u, 8u, 16u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_256(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<256u, 16u, 8u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_512(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<512u, 64u, 4u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_1024(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<1024u, 64u, 2u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_2048(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<2048u, 128u, 1u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_4096(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<4096u, 256u, 1u>(s, r, f, h, p); }
#endif
#else
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_32(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<32u, 8u, 16u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_64(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<64u, 8u, 16u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_128(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<128u, 16u, 8u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_256(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<256u, 32u, 4u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_512(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<512u, 64u, 2u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void rfft_even_w32_1024(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<1024u, 128u, 1u>(r, s, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void rfft_even_w32_2048(const Cplx* r, Cplx* s, const Cplx* f, const Cplx* h, RfftWave32Params p) { rfft_even_stockham_entry<2048u, 256u, 1u>(r, s, f, h, p); }

// Exact-64 KiB single-pass fused N = 8192 (H = 4096) RFFT / IRFFT for ds_float2 & FP64 (0 global scratch!)
extern "C" __global__ __launch_bounds__(512)
void rfft_even_w32_4096(const Cplx* real_as_cplx, Cplx* spec_out, const Cplx* fft_tw, const Cplx* half_tw, RfftWave32Params p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int in_base = bid * 4096u;
    #pragma unroll
    for (unsigned int i = tid; i < 4096u; i += 512u) {
        lds_store_raw(smem_raw, 4096u, swz4096(i), real_as_cplx[in_base + i]);
    }
    __syncthreads();
    stockham_lds_4096_swz(smem_raw, tid, fft_tw, false);
    unsigned int out_base = bid * 4097u;
    RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
    #pragma unroll
    for (unsigned int k = tid; k <= 4096u; k += 512u) {
        if (k == 0u) {
            Cplx z0 = lds_load_raw(smem_raw, 4096u, swz4096(0u));
            spec_out[out_base] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
        } else if (k == 4096u) {
            Cplx z0 = lds_load_raw(smem_raw, 4096u, swz4096(0u));
            spec_out[out_base + 4096u] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
        } else {
            Cplx a = lds_load_raw(smem_raw, 4096u, swz4096(k));
            Cplx bval = c_conj(lds_load_raw(smem_raw, 4096u, swz4096(4096u - k)));
            Cplx even_part = c_scale(c_add(a, bval), half_v);
            RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
            RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
            Cplx odd_part = c_make(odd_re, odd_im);
            spec_out[out_base + k] = c_add(even_part, c_mul(odd_part, half_tw[k]));
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_32(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<32u, 8u, 16u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_64(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<64u, 8u, 16u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_128(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<128u, 16u, 8u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_256(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<256u, 32u, 4u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_512(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<512u, 64u, 2u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(128) void irfft_even_w32_1024(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<1024u, 128u, 1u>(s, r, f, h, p); }
extern "C" __global__ __launch_bounds__(256) void irfft_even_w32_2048(const Cplx* s, Cplx* r, const Cplx* f, const Cplx* h, RfftWave32Params p) { irfft_even_stockham_entry<2048u, 256u, 1u>(s, r, f, h, p); }

extern "C" __global__ __launch_bounds__(512)
void irfft_even_w32_4096(const Cplx* spec_in, Cplx* real_as_cplx_out, const Cplx* fft_tw, const Cplx* half_tw, RfftWave32Params p) {
    extern __shared__ unsigned char smem_raw[];
    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int sbase = bid * 4097u;
    #pragma unroll
    for (unsigned int k = tid; k < 4096u; k += 512u) {
        Cplx z;
        if (k == 0u) {
            RealT dc = c_re(spec_in[sbase]);
            RealT nyq = c_re(spec_in[sbase + 4096u]);
            z = c_make(r_add(dc, nyq), r_sub(dc, nyq));
        } else {
            Cplx a = spec_in[sbase + k];
            Cplx bval = c_conj(spec_in[sbase + (4096u - k)]);
            Cplx sum = c_add(a, bval);
            Cplx diff = c_sub(a, bval);
            Cplx rot = c_mul(diff, c_conj(half_tw[k]));
            z = c_make(r_sub(c_re(sum), c_im(rot)), r_add(c_im(sum), c_re(rot)));
        }
        lds_store_raw(smem_raw, 4096u, swz4096(k), z);
    }
    __syncthreads();
    stockham_lds_4096_swz(smem_raw, tid, fft_tw, true);
    unsigned int obase = bid * 4096u;
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    #pragma unroll
    for (unsigned int i = tid; i < 4096u; i += 512u) {
        real_as_cplx_out[obase + i] = c_scale(lds_load_raw(smem_raw, 4096u, swz4096(i)), sc);
    }
}
#endif
