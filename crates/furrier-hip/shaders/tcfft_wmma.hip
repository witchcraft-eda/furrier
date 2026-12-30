// ---- RDNA 4 (gfx1201) 16x16x16 FP16 / BF16 WMMA Radix-16 tcFFT (N in {16, 256, 4096}) ----
//
// Computes radix-16 DFT stages as 16x16x16 matrix-matrix products:
//   Y_re = W_re * X_re - W_im * X_im
//   Y_im = W_re * X_im + W_im * X_re
// using native RDNA 4 wave32 WMMA builtins (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`
// and `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12`) with FP32 accumulation, and a clean
// LDS FP32 fallback on non-gfx12 targets so every HIP GPU architecture compiles and executes.

typedef _Float16 tc_half8 __attribute__((ext_vector_type(8)));
typedef short tc_bf16x8 __attribute__((ext_vector_type(8)));
typedef float tc_float8 __attribute__((ext_vector_type(8)));

struct TcHalf2Bits {
    _Float16 re;
    _Float16 im;
};

__device__ __forceinline__ float tc_f16_to_f32(unsigned short bits) {
    _Float16 h = *reinterpret_cast<const _Float16*>(&bits);
    return (float)h;
}

__device__ __forceinline__ unsigned short tc_f32_to_f16(float v) {
    _Float16 h = (_Float16)v;
    return *reinterpret_cast<const unsigned short*>(&h);
}

__device__ __forceinline__ float tc_bf16_to_f32(unsigned short bits) {
    unsigned int u = ((unsigned int)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short tc_f32_to_bf16(float v) {
    unsigned int u = __float_as_uint(v);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float2 tc_unpack_f16(unsigned int raw) {
    return make_float2(
        tc_f16_to_f32((unsigned short)(raw & 0xFFFFu)),
        tc_f16_to_f32((unsigned short)(raw >> 16)));
}

__device__ __forceinline__ unsigned int tc_pack_f16(float2 v) {
    unsigned int lo = (unsigned int)tc_f32_to_f16(v.x);
    unsigned int hi = (unsigned int)tc_f32_to_f16(v.y);
    return lo | (hi << 16);
}

__device__ __forceinline__ float2 tc_unpack_bf16(unsigned int raw) {
    return make_float2(
        tc_bf16_to_f32((unsigned short)(raw & 0xFFFFu)),
        tc_bf16_to_f32((unsigned short)(raw >> 16)));
}

__device__ __forceinline__ unsigned int tc_pack_bf16(float2 v) {
    unsigned int lo = (unsigned int)tc_f32_to_bf16(v.x);
    unsigned int hi = (unsigned int)tc_f32_to_bf16(v.y);
    return lo | (hi << 16);
}

__device__ __forceinline__ float2 tc_cmul(float2 a, float2 b) {
    return make_float2(fmaf(a.x, b.x, -(a.y * b.y)), fmaf(a.x, b.y, a.y * b.x));
}

// Execute D = A * B + C for 16x16 matrices in LDS (stride 17 avoids 32-bank LDS conflicts).
// On RDNA 4 (gfx1201 wave32), dispatches hardware `v_wmma_f32_16x16x16_f16`; on older targets,
// computes the exact same 16x16 FP32-accumulated product cooperatively across the 32 wave lanes.
__device__ __forceinline__ void tc_matmul_16x16_f16(
    const unsigned short* a_lds,
    unsigned int a_stride,
    const unsigned short* b_lds,
    unsigned int b_stride,
    float* c_lds,
    unsigned int c_stride,
    float beta,
    float alpha,
    unsigned int lane)
{
#if defined(FURRIER_GFX12) && defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
    unsigned int row = lane & 15u;
    unsigned int half_grp = lane >> 4;
    unsigned int k0 = half_grp * 8u;
    tc_half8 a_frag;
    tc_half8 b_frag;
    tc_float8 c_frag;

    #pragma unroll
    for (unsigned int k = 0u; k < 8u; ++k) {
        unsigned short ab = a_lds[row * a_stride + (k0 + k)];
        unsigned short bb = b_lds[(k0 + k) * b_stride + row];
        a_frag[k] = *reinterpret_cast<const _Float16*>(&ab);
        b_frag[k] = *reinterpret_cast<const _Float16*>(&bb);
        c_frag[k] = 0.0f;
    }

    tc_float8 d_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, c_frag);

    #pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
        unsigned int out_r = k0 + r;
        unsigned int idx = out_r * c_stride + row;
        float prev = (beta == 0.0f) ? 0.0f : (beta * c_lds[idx]);
        c_lds[idx] = prev + alpha * d_frag[r];
    }
    return;
#endif
#endif

    // Portable wave32 LDS fallback (8 outputs per lane across 32 lanes = 256 outputs).
    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int col = idx & 15u;
        float acc = 0.0f;

        #pragma unroll
        for (unsigned int k = 0u; k < 16u; ++k) {
            float av = tc_f16_to_f32(a_lds[r * a_stride + k]);
            float bv = tc_f16_to_f32(b_lds[k * b_stride + col]);
            acc = fmaf(av, bv, acc);
        }

        unsigned int out_i = r * c_stride + col;
        float prev = (beta == 0.0f) ? 0.0f : (beta * c_lds[out_i]);
        c_lds[out_i] = prev + alpha * acc;
    }
}

__device__ __forceinline__ void tc_matmul_16x16_bf16(
    const unsigned short* a_lds,
    unsigned int a_stride,
    const unsigned short* b_lds,
    unsigned int b_stride,
    float* c_lds,
    unsigned int c_stride,
    float beta,
    float alpha,
    unsigned int lane)
{
#if defined(FURRIER_GFX12) && defined(__has_builtin)
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
    unsigned int row = lane & 15u;
    unsigned int half_grp = lane >> 4;
    unsigned int k0 = half_grp * 8u;
    tc_bf16x8 a_frag;
    tc_bf16x8 b_frag;
    tc_float8 c_frag;

    #pragma unroll
    for (unsigned int k = 0u; k < 8u; ++k) {
        a_frag[k] = (short)a_lds[row * a_stride + (k0 + k)];
        b_frag[k] = (short)b_lds[(k0 + k) * b_stride + row];
        c_frag[k] = 0.0f;
    }

    tc_float8 d_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, c_frag);

    #pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
        unsigned int out_r = k0 + r;
        unsigned int idx = out_r * c_stride + row;
        float prev = (beta == 0.0f) ? 0.0f : (beta * c_lds[idx]);
        c_lds[idx] = prev + alpha * d_frag[r];
    }
    return;
#endif
#endif

    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int col = idx & 15u;
        float acc = 0.0f;

        #pragma unroll
        for (unsigned int k = 0u; k < 16u; ++k) {
            float av = tc_bf16_to_f32(a_lds[r * a_stride + k]);
            float bv = tc_bf16_to_f32(b_lds[k * b_stride + col]);
            acc = fmaf(av, bv, acc);
        }

        unsigned int out_i = r * c_stride + col;
        float prev = (beta == 0.0f) ? 0.0f : (beta * c_lds[out_i]);
        c_lds[out_i] = prev + alpha * acc;
    }
}

// Complex 16x16 WMMA DFT: Y = W * X (when left_mul == true) or Y = X * W (when left_mul == false).
// Uses 4 real 16x16x16 WMMA calls in LDS with FP32 accumulation.
__device__ __forceinline__ void tc_complex_dft16_f16(
    const unsigned short* wr_lds,
    const unsigned short* wi_lds,
    const unsigned short* xr_lds,
    const unsigned short* xi_lds,
    float* yr_lds,
    float* yi_lds,
    bool left_mul,
    bool inv,
    unsigned int lane)
{
    float sgn = inv ? 1.0f : -1.0f;
    if (left_mul) {
        tc_matmul_16x16_f16(wr_lds, 17u, xr_lds, 17u, yr_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_f16(wi_lds, 17u, xi_lds, 17u, yr_lds, 17u, 1.0f, -sgn, lane);
        tc_matmul_16x16_f16(wr_lds, 17u, xi_lds, 17u, yi_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_f16(wi_lds, 17u, xr_lds, 17u, yi_lds, 17u, 1.0f, sgn, lane);
    } else {
        tc_matmul_16x16_f16(xr_lds, 17u, wr_lds, 17u, yr_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_f16(xi_lds, 17u, wi_lds, 17u, yr_lds, 17u, 1.0f, -sgn, lane);
        tc_matmul_16x16_f16(xi_lds, 17u, wr_lds, 17u, yi_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_f16(xr_lds, 17u, wi_lds, 17u, yi_lds, 17u, 1.0f, sgn, lane);
    }
}

__device__ __forceinline__ void tc_complex_dft16_bf16(
    const unsigned short* wr_lds,
    const unsigned short* wi_lds,
    const unsigned short* xr_lds,
    const unsigned short* xi_lds,
    float* yr_lds,
    float* yi_lds,
    bool left_mul,
    bool inv,
    unsigned int lane)
{
    float sgn = inv ? 1.0f : -1.0f;
    if (left_mul) {
        tc_matmul_16x16_bf16(wr_lds, 17u, xr_lds, 17u, yr_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_bf16(wi_lds, 17u, xi_lds, 17u, yr_lds, 17u, 1.0f, -sgn, lane);
        tc_matmul_16x16_bf16(wr_lds, 17u, xi_lds, 17u, yi_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_bf16(wi_lds, 17u, xr_lds, 17u, yi_lds, 17u, 1.0f, sgn, lane);
    } else {
        tc_matmul_16x16_bf16(xr_lds, 17u, wr_lds, 17u, yr_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_bf16(xi_lds, 17u, wi_lds, 17u, yr_lds, 17u, 1.0f, -sgn, lane);
        tc_matmul_16x16_bf16(xi_lds, 17u, wr_lds, 17u, yi_lds, 17u, 0.0f, 1.0f, lane);
        tc_matmul_16x16_bf16(xr_lds, 17u, wi_lds, 17u, yi_lds, 17u, 1.0f, sgn, lane);
    }
}

// ---- N = 16 Batched (16 FFTs per 32-lane wave) ----

extern "C" __global__ __launch_bounds__(32)
void tcfft_r16_16_f16(
    unsigned int* data,
    const unsigned short* dft16_re,
    const unsigned short* dft16_im,
    const float2* _unused_tw,
    TcFftParams p)
{
    __shared__ unsigned short wr[16 * 17];
    __shared__ unsigned short wi[16 * 17];
    __shared__ unsigned short xr[16 * 17];
    __shared__ unsigned short xi[16 * 17];
    __shared__ float yr[16 * 17];
    __shared__ float yi[16 * 17];

    unsigned int lane = threadIdx.x;
    unsigned int b0 = blockIdx.x * 16u;
    if (b0 >= p.batch) { return; }
    unsigned int tb = (p.batch - b0 < 16u) ? (p.batch - b0) : 16u;

    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        wr[r * 17u + c] = dft16_re[idx];
        wi[r * 17u + c] = dft16_im[idx];
        if (r < tb) {
            unsigned int raw = data[(b0 + r) * 16u + c];
            xr[r * 17u + c] = (unsigned short)(raw & 0xFFFFu);
            xi[r * 17u + c] = (unsigned short)(raw >> 16);
        } else {
            xr[r * 17u + c] = 0u;
            xi[r * 17u + c] = 0u;
        }
    }
    __syncthreads();

    // Row-major batch X[b, n]: Y = X * W_16 (right multiply).
    tc_complex_dft16_f16(wr, wi, xr, xi, yr, yi, false, p.inverse != 0u, lane);
    __syncthreads();

    float s = p.scale;
    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        if (r < tb) {
            float2 v = make_float2(yr[r * 17u + c] * s, yi[r * 17u + c] * s);
            data[(b0 + r) * 16u + c] = tc_pack_f16(v);
        }
    }
}

extern "C" __global__ __launch_bounds__(32)
void tcfft_r16_16_bf16(
    unsigned int* data,
    const unsigned short* dft16_re,
    const unsigned short* dft16_im,
    const float2* _unused_tw,
    TcFftParams p)
{
    __shared__ unsigned short wr[16 * 17];
    __shared__ unsigned short wi[16 * 17];
    __shared__ unsigned short xr[16 * 17];
    __shared__ unsigned short xi[16 * 17];
    __shared__ float yr[16 * 17];
    __shared__ float yi[16 * 17];

    unsigned int lane = threadIdx.x;
    unsigned int b0 = blockIdx.x * 16u;
    if (b0 >= p.batch) { return; }
    unsigned int tb = (p.batch - b0 < 16u) ? (p.batch - b0) : 16u;

    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        wr[r * 17u + c] = dft16_re[idx];
        wi[r * 17u + c] = dft16_im[idx];
        if (r < tb) {
            unsigned int raw = data[(b0 + r) * 16u + c];
            xr[r * 17u + c] = (unsigned short)(raw & 0xFFFFu);
            xi[r * 17u + c] = (unsigned short)(raw >> 16);
        } else {
            xr[r * 17u + c] = 0u;
            xi[r * 17u + c] = 0u;
        }
    }
    __syncthreads();

    tc_complex_dft16_bf16(wr, wi, xr, xi, yr, yi, false, p.inverse != 0u, lane);
    __syncthreads();

    float s = p.scale;
    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        if (r < tb) {
            float2 v = make_float2(yr[r * 17u + c] * s, yi[r * 17u + c] * s);
            data[(b0 + r) * 16u + c] = tc_pack_bf16(v);
        }
    }
}

// ---- N = 256 (16 x 16 Radix-16 WMMA in LDS, 1 wave32 per FFT) ----

extern "C" __global__ __launch_bounds__(32)
void tcfft_r16_256_f16(
    unsigned int* data,
    const unsigned short* dft16_re,
    const unsigned short* dft16_im,
    const float2* tw256,
    TcFftParams p)
{
    __shared__ unsigned short wr[16 * 17];
    __shared__ unsigned short wi[16 * 17];
    __shared__ unsigned short xr[16 * 17];
    __shared__ unsigned short xi[16 * 17];
    __shared__ float yr[16 * 17];
    __shared__ float yi[16 * 17];

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int base = bid * 256u;
    bool inv = (p.inverse != 0u);

    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        wr[r * 17u + c] = dft16_re[idx];
        wi[r * 17u + c] = dft16_im[idx];
        unsigned int raw = data[base + idx];
        xr[r * 17u + c] = (unsigned short)(raw & 0xFFFFu);
        xi[r * 17u + c] = (unsigned short)(raw >> 16);
    }
    __syncthreads();

    // Pass 1: U = W_16 * X (column DFT-16).
    tc_complex_dft16_f16(wr, wi, xr, xi, yr, yi, true, inv, lane);
    __syncthreads();

    // Inter-factor twiddles W_256^(+- k1 * n2) + quantize back to FP16 LDS for Pass 2.
    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        float2 u = make_float2(yr[r * 17u + c], yi[r * 17u + c]);
        float2 w = tw256[idx];
        if (inv) { w.y = -w.y; }
        float2 v = tc_cmul(u, w);
        xr[r * 17u + c] = tc_f32_to_f16(v.x);
        xi[r * 17u + c] = tc_f32_to_f16(v.y);
    }
    __syncthreads();

    // Pass 2: Y = V * W_16 (row DFT-16), stored transposed as out[k2 * 16 + k1] = Y[k1, k2].
    tc_complex_dft16_f16(wr, wi, xr, xi, yr, yi, false, inv, lane);
    __syncthreads();

    float s = p.scale;
    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int k1 = idx >> 4;
        unsigned int k2 = idx & 15u;
        float2 v = make_float2(yr[k1 * 17u + k2] * s, yi[k1 * 17u + k2] * s);
        data[base + k2 * 16u + k1] = tc_pack_f16(v);
    }
}

extern "C" __global__ __launch_bounds__(32)
void tcfft_r16_256_bf16(
    unsigned int* data,
    const unsigned short* dft16_re,
    const unsigned short* dft16_im,
    const float2* tw256,
    TcFftParams p)
{
    __shared__ unsigned short wr[16 * 17];
    __shared__ unsigned short wi[16 * 17];
    __shared__ unsigned short xr[16 * 17];
    __shared__ unsigned short xi[16 * 17];
    __shared__ float yr[16 * 17];
    __shared__ float yi[16 * 17];

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int lane = threadIdx.x;
    unsigned int base = bid * 256u;
    bool inv = (p.inverse != 0u);

    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        wr[r * 17u + c] = dft16_re[idx];
        wi[r * 17u + c] = dft16_im[idx];
        unsigned int raw = data[base + idx];
        xr[r * 17u + c] = (unsigned short)(raw & 0xFFFFu);
        xi[r * 17u + c] = (unsigned short)(raw >> 16);
    }
    __syncthreads();

    tc_complex_dft16_bf16(wr, wi, xr, xi, yr, yi, true, inv, lane);
    __syncthreads();

    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int r = idx >> 4;
        unsigned int c = idx & 15u;
        float2 u = make_float2(yr[r * 17u + c], yi[r * 17u + c]);
        float2 w = tw256[idx];
        if (inv) { w.y = -w.y; }
        float2 v = tc_cmul(u, w);
        xr[r * 17u + c] = tc_f32_to_bf16(v.x);
        xi[r * 17u + c] = tc_f32_to_bf16(v.y);
    }
    __syncthreads();

    tc_complex_dft16_bf16(wr, wi, xr, xi, yr, yi, false, inv, lane);
    __syncthreads();

    float s = p.scale;
    for (unsigned int idx = lane; idx < 256u; idx += 32u) {
        unsigned int k1 = idx >> 4;
        unsigned int k2 = idx & 15u;
        float2 v = make_float2(yr[k1 * 17u + k2] * s, yi[k1 * 17u + k2] * s);
        data[base + k2 * 16u + k1] = tc_pack_bf16(v);
    }
}

// ---- N = 4096 (16 x 16 x 16 Radix-16 WMMA in 64 KiB LDS, 4 waves = 128 threads/block) ----
// `tw4096` packs Stage-0 twiddles [0..4096) (`W_4096^(k0 * (16*n1 + n2))`) followed by
// Stage-1 twiddles [4096..4352) (`W_256^(k1 * n2)`).

extern "C" __global__ __launch_bounds__(128)
void tcfft_r16_4096_f16(
    unsigned int* data,
    const unsigned short* dft16_re,
    const unsigned short* dft16_im,
    const float2* tw4096,
    TcFftParams p)
{
    __shared__ unsigned short wr[16 * 17];
    __shared__ unsigned short wi[16 * 17];
    __shared__ unsigned int cube[4096];
    __shared__ unsigned short w_xr[4][16 * 17];
    __shared__ unsigned short w_xi[4][16 * 17];
    __shared__ float w_yr[4][16 * 17];
    __shared__ float w_yi[4][16 * 17];

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int wave = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int base = bid * 4096u;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < 256u; i += 128u) {
        unsigned int r = i >> 4;
        unsigned int c = i & 15u;
        wr[r * 17u + c] = dft16_re[i];
        wi[r * 17u + c] = dft16_im[i];
    }
    for (unsigned int i = tid; i < 4096u; i += 128u) {
        cube[i] = data[base + i];
    }
    __syncthreads();

    // Stage 0: axis-0 radix-16 DFT across 16 slices `j = n1 in 0..16`, `X[n0, n1, n2]` (4 slices/wave).
    for (unsigned int j = wave; j < 16u; j += 4u) {
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int n0 = idx >> 4;
            unsigned int n2 = idx & 15u;
            unsigned int raw = cube[(n0 << 8) | (j << 4) | n2];
            w_xr[wave][n0 * 17u + n2] = (unsigned short)(raw & 0xFFFFu);
            w_xi[wave][n0 * 17u + n2] = (unsigned short)(raw >> 16);
        }
        __syncwarp();
        tc_complex_dft16_f16(wr, wi, w_xr[wave], w_xi[wave], w_yr[wave], w_yi[wave], true, inv, lane);
        __syncwarp();
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int k0 = idx >> 4;
            unsigned int n2 = idx & 15u;
            float2 u = make_float2(w_yr[wave][k0 * 17u + n2], w_yi[wave][k0 * 17u + n2]);
            float2 w = tw4096[(k0 << 8) | (j << 4) | n2];
            if (inv) { w.y = -w.y; }
            cube[(k0 << 8) | (j << 4) | n2] = tc_pack_f16(tc_cmul(u, w));
        }
    }
    __syncthreads();

    // Stages 1 & 2: per `k0` slice (256 elements = 16x16), run axis-1 DFT + W_256 + axis-2 DFT.
    const float2* tw256 = tw4096 + 4096u;
    float s = p.scale;

    for (unsigned int k0 = wave; k0 < 16u; k0 += 4u) {
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int n1 = idx >> 4;
            unsigned int n2 = idx & 15u;
            unsigned int raw = cube[(k0 << 8) | idx];
            w_xr[wave][n1 * 17u + n2] = (unsigned short)(raw & 0xFFFFu);
            w_xi[wave][n1 * 17u + n2] = (unsigned short)(raw >> 16);
        }
        __syncwarp();
        tc_complex_dft16_f16(wr, wi, w_xr[wave], w_xi[wave], w_yr[wave], w_yi[wave], true, inv, lane);
        __syncwarp();
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int k1 = idx >> 4;
            unsigned int n2 = idx & 15u;
            float2 u = make_float2(w_yr[wave][k1 * 17u + n2], w_yi[wave][k1 * 17u + n2]);
            float2 w = tw256[idx];
            if (inv) { w.y = -w.y; }
            float2 v = tc_cmul(u, w);
            w_xr[wave][k1 * 17u + n2] = tc_f32_to_f16(v.x);
            w_xi[wave][k1 * 17u + n2] = tc_f32_to_f16(v.y);
        }
        __syncwarp();
        tc_complex_dft16_f16(wr, wi, w_xr[wave], w_xi[wave], w_yr[wave], w_yi[wave], false, inv, lane);
        __syncwarp();
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int k1 = idx >> 4;
            unsigned int k2 = idx & 15u;
            float2 v = make_float2(w_yr[wave][k1 * 17u + k2] * s, w_yi[wave][k1 * 17u + k2] * s);
            data[base + (k2 << 8) + (k1 << 4) + k0] = tc_pack_f16(v);
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void tcfft_r16_4096_bf16(
    unsigned int* data,
    const unsigned short* dft16_re,
    const unsigned short* dft16_im,
    const float2* tw4096,
    TcFftParams p)
{
    __shared__ unsigned short wr[16 * 17];
    __shared__ unsigned short wi[16 * 17];
    __shared__ unsigned int cube[4096];
    __shared__ unsigned short w_xr[4][16 * 17];
    __shared__ unsigned short w_xi[4][16 * 17];
    __shared__ float w_yr[4][16 * 17];
    __shared__ float w_yi[4][16 * 17];

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int wave = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int base = bid * 4096u;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < 256u; i += 128u) {
        unsigned int r = i >> 4;
        unsigned int c = i & 15u;
        wr[r * 17u + c] = dft16_re[i];
        wi[r * 17u + c] = dft16_im[i];
    }
    for (unsigned int i = tid; i < 4096u; i += 128u) {
        cube[i] = data[base + i];
    }
    __syncthreads();

    for (unsigned int j = wave; j < 16u; j += 4u) {
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int n0 = idx >> 4;
            unsigned int n2 = idx & 15u;
            unsigned int raw = cube[(n0 << 8) | (j << 4) | n2];
            w_xr[wave][n0 * 17u + n2] = (unsigned short)(raw & 0xFFFFu);
            w_xi[wave][n0 * 17u + n2] = (unsigned short)(raw >> 16);
        }
        __syncwarp();
        tc_complex_dft16_bf16(wr, wi, w_xr[wave], w_xi[wave], w_yr[wave], w_yi[wave], true, inv, lane);
        __syncwarp();
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int k0 = idx >> 4;
            unsigned int n2 = idx & 15u;
            float2 u = make_float2(w_yr[wave][k0 * 17u + n2], w_yi[wave][k0 * 17u + n2]);
            float2 w = tw4096[(k0 << 8) | (j << 4) | n2];
            if (inv) { w.y = -w.y; }
            cube[(k0 << 8) | (j << 4) | n2] = tc_pack_bf16(tc_cmul(u, w));
        }
    }
    __syncthreads();

    const float2* tw256 = tw4096 + 4096u;
    float s = p.scale;

    for (unsigned int k0 = wave; k0 < 16u; k0 += 4u) {
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int n1 = idx >> 4;
            unsigned int n2 = idx & 15u;
            unsigned int raw = cube[(k0 << 8) | idx];
            w_xr[wave][n1 * 17u + n2] = (unsigned short)(raw & 0xFFFFu);
            w_xi[wave][n1 * 17u + n2] = (unsigned short)(raw >> 16);
        }
        __syncwarp();
        tc_complex_dft16_bf16(wr, wi, w_xr[wave], w_xi[wave], w_yr[wave], w_yi[wave], true, inv, lane);
        __syncwarp();
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int k1 = idx >> 4;
            unsigned int n2 = idx & 15u;
            float2 u = make_float2(w_yr[wave][k1 * 17u + n2], w_yi[wave][k1 * 17u + n2]);
            float2 w = tw256[idx];
            if (inv) { w.y = -w.y; }
            float2 v = tc_cmul(u, w);
            w_xr[wave][k1 * 17u + n2] = tc_f32_to_bf16(v.x);
            w_xi[wave][k1 * 17u + n2] = tc_f32_to_bf16(v.y);
        }
        __syncwarp();
        tc_complex_dft16_bf16(wr, wi, w_xr[wave], w_xi[wave], w_yr[wave], w_yi[wave], false, inv, lane);
        __syncwarp();
        for (unsigned int idx = lane; idx < 256u; idx += 32u) {
            unsigned int k1 = idx >> 4;
            unsigned int k2 = idx & 15u;
            float2 v = make_float2(w_yr[wave][k1 * 17u + k2] * s, w_yi[wave][k1 * 17u + k2] * s);
            data[base + (k2 << 8) + (k1 << 4) + k0] = tc_pack_bf16(v);
        }
    }
}
