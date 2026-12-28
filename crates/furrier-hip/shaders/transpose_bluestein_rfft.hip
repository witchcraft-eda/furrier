// ---- Scale/Copy, Zero, Four-Step Twiddle, 32x32 Bank-Conflict-Free SoA LDS Transpose ----

extern "C" __global__ __launch_bounds__(256) void zero_u32(unsigned int* dst, ZeroU32Params p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < p.count_u32) {
        dst[gid] = 0u;
    }
}

extern "C" __global__ __launch_bounds__(256) void scale_copy(const Cplx* src, Cplx* dst, ScaleCopyParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.count) { return; }
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = c_scale(src[gid], s);
}

extern "C" __global__ __launch_bounds__(256) void four_step_twiddle(Cplx* data, const Cplx* twiddles, FourStepTwiddleParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.total) { return; }
    unsigned int k = gid % p.mat_len;
    Cplx w = twiddles[k];
    if (p.inverse != 0u) { w = c_conj(w); }
    data[gid] = c_mul(data[gid], w);
}

// 32x32 SoA bank-conflict-free tiled transpose (blockDim = (32, 8, 1), 4 elems/thread).
extern "C" __global__ __launch_bounds__(256) void transpose_2d(const Cplx* src, Cplx* dst, TransposeParams p) {
#ifdef FURRIER_IS_F32
    __shared__ float t_re[32][33];
    __shared__ float t_im[32][33];
#elif defined(FURRIER_IS_DS)
    __shared__ float t_r0[32][33];
    __shared__ float t_r1[32][33];
    __shared__ float t_i0[32][33];
    __shared__ float t_i1[32][33];
#else
    __shared__ double t_re[32][33];
    __shared__ double t_im[32][33];
#endif
    unsigned int b = blockIdx.z;
    if (b >= p.batch) { return; }
    unsigned int mat_off = b * p.rows * p.cols;
    unsigned int x = blockIdx.x * 32u + threadIdx.x;
    unsigned int y0 = blockIdx.y * 32u + threadIdx.y;

    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int y = y0 + j;
        if (y < p.rows && x < p.cols) {
            Cplx v = src[mat_off + y * p.cols + x];
#ifdef FURRIER_IS_F32
            t_re[threadIdx.y + j][threadIdx.x] = v.x;
            t_im[threadIdx.y + j][threadIdx.x] = v.y;
#elif defined(FURRIER_IS_DS)
            t_r0[threadIdx.y + j][threadIdx.x] = v.x;
            t_r1[threadIdx.y + j][threadIdx.x] = v.y;
            t_i0[threadIdx.y + j][threadIdx.x] = v.z;
            t_i1[threadIdx.y + j][threadIdx.x] = v.w;
#else
            t_re[threadIdx.y + j][threadIdx.x] = v.x;
            t_im[threadIdx.y + j][threadIdx.x] = v.y;
#endif
        }
    }
    __syncthreads();

    unsigned int ox = blockIdx.y * 32u + threadIdx.x;
    unsigned int oy0 = blockIdx.x * 32u + threadIdx.y;
    #pragma unroll
    for (unsigned int j = 0u; j < 32u; j += 8u) {
        unsigned int oy = oy0 + j;
        if (oy < p.cols && ox < p.rows) {
#ifdef FURRIER_IS_F32
            Cplx v = make_float2(t_re[threadIdx.x][threadIdx.y + j], t_im[threadIdx.x][threadIdx.y + j]);
#elif defined(FURRIER_IS_DS)
            Cplx v = make_float4(
                t_r0[threadIdx.x][threadIdx.y + j], t_r1[threadIdx.x][threadIdx.y + j],
                t_i0[threadIdx.x][threadIdx.y + j], t_i1[threadIdx.x][threadIdx.y + j]);
#else
            Cplx v = make_double2(t_re[threadIdx.x][threadIdx.y + j], t_im[threadIdx.x][threadIdx.y + j]);
#endif
            dst[mat_off + oy * p.rows + ox] = v;
        }
    }
}

// ---- Bluestein arbitrary-size convolution kernels ----

extern "C" __global__ __launch_bounds__(256) void bluestein_prep(
    const Cplx* src, Cplx* padded, const Cplx* chirp, BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.m) { return; }
    unsigned int b = gid / p.m;
    unsigned int i = gid - b * p.m;
    if (i < p.n) {
        Cplx x = src[b * p.n + i];
        if (p.inverse != 0u) { x = c_conj(x); }
        padded[gid] = c_mul(x, chirp[i]);
    } else {
        padded[gid] = c_zero();
    }
}

extern "C" __global__ __launch_bounds__(256) void bluestein_mul(
    Cplx* padded, const Cplx* kernel_fft, BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.m) { return; }
    unsigned int i = gid % p.m;
    padded[gid] = c_mul(padded[gid], kernel_fft[i]);
}

extern "C" __global__ __launch_bounds__(256) void bluestein_finish(
    const Cplx* padded, Cplx* dst, const Cplx* chirp, BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    Cplx y = c_mul(padded[b * p.m + i], chirp[i]);
    if (p.inverse != 0u) { y = c_conj(y); }
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = c_scale(y, s);
}

// ---- RFFT / IRFFT unpack/pack helpers (for large or odd lengths) ----

extern "C" __global__ __launch_bounds__(256) void rfft_unpack_even(
    const Cplx* z, Cplx* spec, const Cplx* half_twiddles, RfftParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int zbase = b * p.half_n;

    if (k == 0u) {
        Cplx z0 = z[zbase];
        spec[gid] = c_make(r_add(c_re(z0), c_im(z0)), r_zero());
        return;
    }
    if (k == p.half_n) {
        Cplx z0 = z[zbase];
        spec[gid] = c_make(r_sub(c_re(z0), c_im(z0)), r_zero());
        return;
    }

    Cplx a = z[zbase + k];
    Cplx bval = c_conj(z[zbase + (p.half_n - k)]);
    RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
    Cplx even_part = c_scale(c_add(a, bval), half_v);
    RealT odd_re = r_mul(r_sub(c_im(a), c_im(bval)), half_v);
    RealT odd_im = r_mul(r_sub(c_re(bval), c_re(a)), half_v);
    Cplx odd_part = c_make(odd_re, odd_im);
    spec[gid] = c_add(even_part, c_mul(odd_part, half_twiddles[k]));
}

extern "C" __global__ __launch_bounds__(256) void irfft_pack_even(
    const Cplx* spec, Cplx* z, const Cplx* half_twiddles, RfftParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.half_n) { return; }
    unsigned int b = gid / p.half_n;
    unsigned int k = gid - b * p.half_n;
    unsigned int sbase = b * p.spec_len;

    if (k == 0u) {
        RealT dc = c_re(spec[sbase]);
        RealT nyq = c_re(spec[sbase + p.half_n]);
        z[gid] = c_make(r_add(dc, nyq), r_sub(dc, nyq));
        return;
    }

    Cplx a = spec[sbase + k];
    Cplx bval = c_conj(spec[sbase + (p.half_n - k)]);
    Cplx sum = c_add(a, bval);
    Cplx diff = c_sub(a, bval);
    Cplx rot = c_mul(diff, c_conj(half_twiddles[k]));
    z[gid] = c_make(r_sub(c_re(sum), c_im(rot)), r_add(c_im(sum), c_re(rot)));
}

extern "C" __global__ __launch_bounds__(256) void real_to_complex(const RealT* src, Cplx* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    dst[gid] = c_make(src[gid], r_zero());
}

extern "C" __global__ __launch_bounds__(256) void slice_spectrum(const Cplx* src, Cplx* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    dst[gid] = src[b * p.n + k];
}

extern "C" __global__ __launch_bounds__(256) void expand_hermitian(const Cplx* spec, Cplx* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    unsigned int sbase = b * p.spec_len;
    if (k == 0u) {
        dst[gid] = c_make(c_re(spec[sbase]), r_zero());
    } else if (k < p.spec_len) {
        dst[gid] = spec[sbase + k];
    } else {
        dst[gid] = c_conj(spec[sbase + (p.n - k)]);
    }
}

extern "C" __global__ __launch_bounds__(256) void complex_to_real(const Cplx* src, RealT* dst, RfftParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = r_mul(c_re(src[gid]), s);
}
