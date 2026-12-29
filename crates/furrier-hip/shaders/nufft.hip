// ---- NUFFT Type-1 GPU Spreading + Type-2 Interpolation + Deconvolution (1D/2D/3D) ----

__device__ __forceinline__ void atomicAdd_f64(double* addr, double val) {
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        double sum = __longlong_as_double((long long)assumed) + val;
        old = atomicCAS(addr_ull, assumed, (unsigned long long)__double_as_longlong(sum));
    } while (assumed != old);
}

extern "C" __global__ __launch_bounds__(256) void nufft_double2_to_ds(
    unsigned char* grid_raw, NufftDeconvParams p)
{
#ifdef FURRIER_IS_DS
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_grid) { return; }
    const double2* src = reinterpret_cast<const double2*>(grid_raw);
    float4* dst = reinterpret_cast<float4*>(grid_raw);
    double2 v = src[idx];
    float2 re = r_from_f64(v.x);
    float2 im = r_from_f64(v.y);
    dst[idx] = make_float4(re.x, re.y, im.x, im.y);
#else
    (void)grid_raw;
    (void)p;
#endif
}

extern "C" __global__ __launch_bounds__(256) void nufft_spread_1d(
    const double* x_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftInterp1dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u = x_coords[j] * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;
    Cplx cj = c_vals[j];

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float uf = (float)u;
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        float z = ((float)gi - uf) * inv_hw;
        float arg = 1.0f - z * z;
        if (arg > 0.0f) {
            float w = expf(beta_f * (sqrtf(arg) - 1.0f));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            atomicAdd(&grid_f[2u * (unsigned int)wrapped], cj.x * w);
            atomicAdd(&grid_f[2u * (unsigned int)wrapped + 1u], cj.y * w);
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double cr = r_to_f64(c_re(cj));
    double ci = r_to_f64(c_im(cj));
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        if (arg > 0.0) {
            double w = exp(p.beta * (sqrt(arg) - 1.0));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            atomicAdd_f64(&grid_d[2u * (unsigned int)wrapped], cr * w);
            atomicAdd_f64(&grid_d[2u * (unsigned int)wrapped + 1u], ci * w);
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void nufft_spread_2d(
    const double* x1_coords,
    const double* x2_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftInterp2dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    Cplx cj = c_vals[j];

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1;
    float u2f = (float)u2;
    float w1_arr[24], w2_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int row = idx1_arr[t1] * p.g2;
        float cr1 = cj.x * w1;
        float ci1 = cj.y * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            unsigned int cell = row + idx2_arr[t2];
            atomicAdd(&grid_f[2u * cell], cr1 * w2);
            atomicAdd(&grid_f[2u * cell + 1u], ci1 * w2);
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);
    }
    double cr = r_to_f64(c_re(cj));
    double ci = r_to_f64(c_im(cj));
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int row = idx1_arr[t1] * p.g2;
        double cr1 = cr * w1;
        double ci1 = ci * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int cell = row + idx2_arr[t2];
            atomicAdd_f64(&grid_d[2u * cell], cr1 * w2);
            atomicAdd_f64(&grid_d[2u * cell + 1u], ci1 * w2);
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void nufft_spread_3d(
    const double* x1_coords,
    const double* x2_coords,
    const double* x3_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftInterp3dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    double u3 = x3_coords[j] * ((double)p.g3 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    u3 = u3 - floor(u3 / (double)p.g3) * (double)p.g3;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    int i3_0 = (int)floor(u3) - half_w + 1;
    Cplx cj = c_vals[j];

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1, u2f = (float)u2, u3f = (float)u3;
    float w1_arr[24], w2_arr[24], w3_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);

        int g3i = i3_0 + (int)t;
        float z3 = ((float)g3i - u3f) * inv_hw;
        float a3 = 1.0f - z3 * z3;
        w3_arr[t] = (a3 > 0.0f) ? expf(beta_f * (sqrtf(a3) - 1.0f)) : 0.0f;
        int m3 = g3i % (int)p.g3;
        idx3_arr[t] = (unsigned int)((m3 < 0) ? (m3 + (int)p.g3) : m3);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int plane = idx1_arr[t1] * p.g2;
        float cr1 = cj.x * w1, ci1 = cj.y * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            unsigned int row = (plane + idx2_arr[t2]) * p.g3;
            float cr12 = cr1 * w2, ci12 = ci1 * w2;
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                float w3 = w3_arr[t3];
                if (w3 == 0.0f) { continue; }
                unsigned int cell = row + idx3_arr[t3];
                atomicAdd(&grid_f[2u * cell], cr12 * w3);
                atomicAdd(&grid_f[2u * cell + 1u], ci12 * w3);
            }
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24], w3_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int m1 = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((m1 < 0) ? (m1 + (int)p.g1) : m1);

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int m2 = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((m2 < 0) ? (m2 + (int)p.g2) : m2);

        int g3i = i3_0 + (int)t;
        double z3 = ((double)g3i - u3) * inv_hw;
        double a3 = 1.0 - z3 * z3;
        w3_arr[t] = (a3 > 0.0) ? exp(p.beta * (sqrt(a3) - 1.0)) : 0.0;
        int m3 = g3i % (int)p.g3;
        idx3_arr[t] = (unsigned int)((m3 < 0) ? (m3 + (int)p.g3) : m3);
    }
    double cr = r_to_f64(c_re(cj));
    double ci = r_to_f64(c_im(cj));
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int plane = idx1_arr[t1] * p.g2;
        double cr1 = cr * w1, ci1 = ci * w1;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int row = (plane + idx2_arr[t2]) * p.g3;
            double cr12 = cr1 * w2, ci12 = ci1 * w2;
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                double w3 = w3_arr[t3];
                if (w3 == 0.0) { continue; }
                unsigned int cell = row + idx3_arr[t3];
                atomicAdd_f64(&grid_d[2u * cell], cr12 * w3);
                atomicAdd_f64(&grid_d[2u * cell + 1u], ci12 * w3);
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void nufft_deconvolve_1d(
    const Cplx* grid_fft, const RealT* inv_phi, Cplx* modes_out, NufftDeconvParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_modes) { return; }
    int half_m = (int)(p.n_modes / 2u);
    int k = (int)idx - half_m;
    unsigned int g_idx = (k >= 0) ? (unsigned int)k : (unsigned int)((int)p.n_grid + k);
    modes_out[idx] = c_scale(grid_fft[g_idx], inv_phi[idx]);
}

extern "C" __global__ __launch_bounds__(256) void nufft_pad_deconvolve_1d(
    const Cplx* modes_in, const RealT* inv_phi, Cplx* grid_out, NufftDeconvParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.n_modes) { return; }
    int half_m = (int)(p.n_modes / 2u);
    int k = (int)idx - half_m;
    unsigned int g_idx = (k >= 0) ? (unsigned int)k : (unsigned int)((int)p.n_grid + k);
    grid_out[g_idx] = c_scale(modes_in[idx], inv_phi[idx]);
}

extern "C" __global__ __launch_bounds__(256) void nufft_interp_1d(
    const Cplx* grid, const double* x_coords, Cplx* out, NufftInterp1dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double x = x_coords[j];
    double u = x * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;
    Cplx acc = c_zero();
#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float uf = (float)u;
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        float z = ((float)gi - uf) * inv_hw;
        float arg = 1.0f - z * z;
        if (arg > 0.0f) {
            float w = expf(beta_f * (sqrtf(arg) - 1.0f));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            acc = c_add(acc, c_scale(grid[(unsigned int)wrapped], w));
        }
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        if (arg > 0.0) {
            double w = exp(p.beta * (sqrt(arg) - 1.0));
            int wrapped = gi % (int)p.n_grid;
            if (wrapped < 0) { wrapped += (int)p.n_grid; }
            Cplx g = grid[(unsigned int)wrapped];
            acc_re = fma(r_to_f64(c_re(g)), w, acc_re);
            acc_im = fma(r_to_f64(c_im(g)), w, acc_im);
        }
    }
    acc = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
#endif
    out[j] = acc;
}

extern "C" __global__ __launch_bounds__(256) void nufft_deconvolve_2d(
    const Cplx* grid_fft,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    Cplx* modes_out,
    NufftDeconv2dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.m1 * p.m2) { return; }
    unsigned int i1 = idx / p.m2;
    unsigned int i2 = idx - i1 * p.m2;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    RealT s = r_mul(inv_phi1[i1], inv_phi2[i2]);
    modes_out[idx] = c_scale(grid_fft[gi1 * p.g2 + gi2], s);
}

extern "C" __global__ __launch_bounds__(256) void nufft_pad_deconvolve_2d(
    const Cplx* modes_in,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    Cplx* grid_out,
    NufftDeconv2dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.m1 * p.m2) { return; }
    unsigned int i1 = idx / p.m2;
    unsigned int i2 = idx - i1 * p.m2;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    RealT s = r_mul(inv_phi1[i1], inv_phi2[i2]);
    grid_out[gi1 * p.g2 + gi2] = c_scale(modes_in[idx], s);
}

extern "C" __global__ __launch_bounds__(256) void nufft_interp_2d(
    const Cplx* grid,
    const double* x1_coords,
    const double* x2_coords,
    Cplx* out,
    NufftInterp2dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    Cplx acc = c_zero();

#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1, u2f = (float)u2;
    float w1_arr[24], w2_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((w1m < 0) ? (w1m + (int)p.g1) : w1m);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((w2m < 0) ? (w2m + (int)p.g2) : w2m);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int row_off = idx1_arr[t1] * p.g2;
        Cplx row_acc = c_zero();
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            row_acc = c_add(row_acc, c_scale(grid[row_off + idx2_arr[t2]], w2));
        }
        acc = c_add(acc, c_scale(row_acc, w1));
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24];
    int idx1_arr[24], idx2_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (w1m < 0) ? (w1m + (int)p.g1) : w1m;

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (w2m < 0) ? (w2m + (int)p.g2) : w2m;
    }
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int row_off = (unsigned int)idx1_arr[t1] * p.g2;
        double row_re = 0.0;
        double row_im = 0.0;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            Cplx g = grid[row_off + (unsigned int)idx2_arr[t2]];
            row_re = fma(r_to_f64(c_re(g)), w2, row_re);
            row_im = fma(r_to_f64(c_im(g)), w2, row_im);
        }
        acc_re = fma(row_re, w1, acc_re);
        acc_im = fma(row_im, w1, acc_im);
    }
    acc = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
#endif
    out[j] = acc;
}

extern "C" __global__ __launch_bounds__(256) void nufft_deconvolve_3d(
    const Cplx* grid_fft,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    const RealT* inv_phi3,
    Cplx* modes_out,
    NufftDeconv3dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m23 = p.m2 * p.m3;
    if (idx >= p.m1 * m23) { return; }
    unsigned int i1 = idx / m23;
    unsigned int rem = idx - i1 * m23;
    unsigned int i2 = rem / p.m3;
    unsigned int i3 = rem - i2 * p.m3;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    int k3 = (int)i3 - (int)(p.m3 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    unsigned int gi3 = (k3 >= 0) ? (unsigned int)k3 : (unsigned int)((int)p.g3 + k3);
    RealT s = r_mul(r_mul(inv_phi1[i1], inv_phi2[i2]), inv_phi3[i3]);
    modes_out[idx] = c_scale(grid_fft[(gi1 * p.g2 + gi2) * p.g3 + gi3], s);
}

extern "C" __global__ __launch_bounds__(256) void nufft_pad_deconvolve_3d(
    const Cplx* modes_in,
    const RealT* inv_phi1,
    const RealT* inv_phi2,
    const RealT* inv_phi3,
    Cplx* grid_out,
    NufftDeconv3dParams p)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int m23 = p.m2 * p.m3;
    if (idx >= p.m1 * m23) { return; }
    unsigned int i1 = idx / m23;
    unsigned int rem = idx - i1 * m23;
    unsigned int i2 = rem / p.m3;
    unsigned int i3 = rem - i2 * p.m3;
    int k1 = (int)i1 - (int)(p.m1 / 2u);
    int k2 = (int)i2 - (int)(p.m2 / 2u);
    int k3 = (int)i3 - (int)(p.m3 / 2u);
    unsigned int gi1 = (k1 >= 0) ? (unsigned int)k1 : (unsigned int)((int)p.g1 + k1);
    unsigned int gi2 = (k2 >= 0) ? (unsigned int)k2 : (unsigned int)((int)p.g2 + k2);
    unsigned int gi3 = (k3 >= 0) ? (unsigned int)k3 : (unsigned int)((int)p.g3 + k3);
    RealT s = r_mul(r_mul(inv_phi1[i1], inv_phi2[i2]), inv_phi3[i3]);
    grid_out[(gi1 * p.g2 + gi2) * p.g3 + gi3] = c_scale(modes_in[idx], s);
}

extern "C" __global__ __launch_bounds__(256) void nufft_interp_3d(
    const Cplx* grid,
    const double* x1_coords,
    const double* x2_coords,
    const double* x3_coords,
    Cplx* out,
    NufftInterp3dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u1 = x1_coords[j] * ((double)p.g1 / TWO_PI);
    double u2 = x2_coords[j] * ((double)p.g2 / TWO_PI);
    double u3 = x3_coords[j] * ((double)p.g3 / TWO_PI);
    u1 = u1 - floor(u1 / (double)p.g1) * (double)p.g1;
    u2 = u2 - floor(u2 / (double)p.g2) * (double)p.g2;
    u3 = u3 - floor(u3 / (double)p.g3) * (double)p.g3;
    int half_w = (int)(p.width / 2u);
    int i1_0 = (int)floor(u1) - half_w + 1;
    int i2_0 = (int)floor(u2) - half_w + 1;
    int i3_0 = (int)floor(u3) - half_w + 1;
    Cplx acc = c_zero();

#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float u1f = (float)u1, u2f = (float)u2, u3f = (float)u3;
    float w1_arr[24], w2_arr[24], w3_arr[24];
    unsigned int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        float z1 = ((float)g1i - u1f) * inv_hw;
        float a1 = 1.0f - z1 * z1;
        w1_arr[t] = (a1 > 0.0f) ? expf(beta_f * (sqrtf(a1) - 1.0f)) : 0.0f;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (unsigned int)((w1m < 0) ? (w1m + (int)p.g1) : w1m);

        int g2i = i2_0 + (int)t;
        float z2 = ((float)g2i - u2f) * inv_hw;
        float a2 = 1.0f - z2 * z2;
        w2_arr[t] = (a2 > 0.0f) ? expf(beta_f * (sqrtf(a2) - 1.0f)) : 0.0f;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (unsigned int)((w2m < 0) ? (w2m + (int)p.g2) : w2m);

        int g3i = i3_0 + (int)t;
        float z3 = ((float)g3i - u3f) * inv_hw;
        float a3 = 1.0f - z3 * z3;
        w3_arr[t] = (a3 > 0.0f) ? expf(beta_f * (sqrtf(a3) - 1.0f)) : 0.0f;
        int w3m = g3i % (int)p.g3;
        idx3_arr[t] = (unsigned int)((w3m < 0) ? (w3m + (int)p.g3) : w3m);
    }
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        float w1 = w1_arr[t1];
        if (w1 == 0.0f) { continue; }
        unsigned int plane_off = idx1_arr[t1] * p.g2;
        Cplx plane_acc = c_zero();
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            float w2 = w2_arr[t2];
            if (w2 == 0.0f) { continue; }
            unsigned int row_off = (plane_off + idx2_arr[t2]) * p.g3;
            Cplx row_acc = c_zero();
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                float w3 = w3_arr[t3];
                if (w3 == 0.0f) { continue; }
                row_acc = c_add(row_acc, c_scale(grid[row_off + idx3_arr[t3]], w3));
            }
            plane_acc = c_add(plane_acc, c_scale(row_acc, w2));
        }
        acc = c_add(acc, c_scale(plane_acc, w1));
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double w1_arr[24], w2_arr[24], w3_arr[24];
    int idx1_arr[24], idx2_arr[24], idx3_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int g1i = i1_0 + (int)t;
        double z1 = ((double)g1i - u1) * inv_hw;
        double a1 = 1.0 - z1 * z1;
        w1_arr[t] = (a1 > 0.0) ? exp(p.beta * (sqrt(a1) - 1.0)) : 0.0;
        int w1m = g1i % (int)p.g1;
        idx1_arr[t] = (w1m < 0) ? (w1m + (int)p.g1) : w1m;

        int g2i = i2_0 + (int)t;
        double z2 = ((double)g2i - u2) * inv_hw;
        double a2 = 1.0 - z2 * z2;
        w2_arr[t] = (a2 > 0.0) ? exp(p.beta * (sqrt(a2) - 1.0)) : 0.0;
        int w2m = g2i % (int)p.g2;
        idx2_arr[t] = (w2m < 0) ? (w2m + (int)p.g2) : w2m;

        int g3i = i3_0 + (int)t;
        double z3 = ((double)g3i - u3) * inv_hw;
        double a3 = 1.0 - z3 * z3;
        w3_arr[t] = (a3 > 0.0) ? exp(p.beta * (sqrt(a3) - 1.0)) : 0.0;
        int w3m = g3i % (int)p.g3;
        idx3_arr[t] = (w3m < 0) ? (w3m + (int)p.g3) : w3m;
    }
    double acc_re = 0.0;
    double acc_im = 0.0;
    for (unsigned int t1 = 0u; t1 < p.width; ++t1) {
        double w1 = w1_arr[t1];
        if (w1 == 0.0) { continue; }
        unsigned int plane_off = (unsigned int)idx1_arr[t1] * p.g2;
        double plane_re = 0.0;
        double plane_im = 0.0;
        for (unsigned int t2 = 0u; t2 < p.width; ++t2) {
            double w2 = w2_arr[t2];
            if (w2 == 0.0) { continue; }
            unsigned int row_off = (plane_off + (unsigned int)idx2_arr[t2]) * p.g3;
            double row_re = 0.0;
            double row_im = 0.0;
            for (unsigned int t3 = 0u; t3 < p.width; ++t3) {
                double w3 = w3_arr[t3];
                if (w3 == 0.0) { continue; }
                Cplx g = grid[row_off + (unsigned int)idx3_arr[t3]];
                row_re = fma(r_to_f64(c_re(g)), w3, row_re);
                row_im = fma(r_to_f64(c_im(g)), w3, row_im);
            }
            plane_re = fma(row_re, w2, plane_re);
            plane_im = fma(row_im, w2, plane_im);
        }
        acc_re = fma(plane_re, w1, acc_re);
        acc_im = fma(plane_im, w1, acc_im);
    }
    acc = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
#endif
    out[j] = acc;
}


// ---- Batched Multi-Channel 1D NUFFT Kernels (Shared Coordinates & ES Weights) ----

extern "C" __global__ __launch_bounds__(256) void nufft_double2_to_ds_batched(
    unsigned char* grid_raw, NufftDeconvBatchedParams p)
{
#ifdef FURRIER_IS_DS
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.batch * p.n_grid;
    if (idx >= total) { return; }
    const double2* src = reinterpret_cast<const double2*>(grid_raw);
    float4* dst = reinterpret_cast<float4*>(grid_raw);
    double2 v = src[idx];
    float2 re = r_from_f64(v.x);
    float2 im = r_from_f64(v.y);
    dst[idx] = make_float4(re.x, re.y, im.x, im.y);
#else
    (void)grid_raw;
    (void)p;
#endif
}

extern "C" __global__ __launch_bounds__(256) void nufft_spread_1d_batched(
    const double* x_coords,
    const Cplx* c_vals,
    unsigned char* grid_raw,
    NufftBatched1dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u = x_coords[j] * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;

#ifdef FURRIER_IS_F32
    float* grid_f = reinterpret_cast<float*>(grid_raw);
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float uf = (float)u;
    float w_arr[24];
    unsigned int idx_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        float z = ((float)gi - uf) * inv_hw;
        float arg = 1.0f - z * z;
        w_arr[t] = (arg > 0.0f) ? expf(beta_f * (sqrtf(arg) - 1.0f)) : 0.0f;
        int wrapped = gi % (int)p.n_grid;
        idx_arr[t] = (unsigned int)((wrapped < 0) ? (wrapped + (int)p.n_grid) : wrapped);
    }
    for (unsigned int b = 0u; b < p.batch; ++b) {
        Cplx cj = c_vals[b * p.n_pts + j];
        unsigned int gbase = b * p.n_grid;
        for (unsigned int t = 0u; t < p.width; ++t) {
            float w = w_arr[t];
            if (w != 0.0f) {
                unsigned int cell = gbase + idx_arr[t];
                atomicAdd(&grid_f[2u * cell], cj.x * w);
                atomicAdd(&grid_f[2u * cell + 1u], cj.y * w);
            }
        }
    }
#else
    double* grid_d = reinterpret_cast<double*>(grid_raw);
    double inv_hw = 2.0 / (double)p.width;
    double w_arr[24];
    unsigned int idx_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        w_arr[t] = (arg > 0.0) ? exp(p.beta * (sqrt(arg) - 1.0)) : 0.0;
        int wrapped = gi % (int)p.n_grid;
        idx_arr[t] = (unsigned int)((wrapped < 0) ? (wrapped + (int)p.n_grid) : wrapped);
    }
    for (unsigned int b = 0u; b < p.batch; ++b) {
        Cplx cj = c_vals[b * p.n_pts + j];
        double cr = r_to_f64(c_re(cj));
        double ci = r_to_f64(c_im(cj));
        unsigned int gbase = b * p.n_grid;
        for (unsigned int t = 0u; t < p.width; ++t) {
            double w = w_arr[t];
            if (w != 0.0) {
                unsigned int cell = gbase + idx_arr[t];
                atomicAdd_f64(&grid_d[2u * cell], cr * w);
                atomicAdd_f64(&grid_d[2u * cell + 1u], ci * w);
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void nufft_deconvolve_1d_batched(
    const Cplx* grid_fft,
    const RealT* inv_phi,
    Cplx* modes_out,
    NufftDeconvBatchedParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n_modes) { return; }
    unsigned int b = gid / p.n_modes;
    unsigned int idx = gid - b * p.n_modes;
    int half_m = (int)(p.n_modes / 2u);
    int k = (int)idx - half_m;
    unsigned int g_idx = (k >= 0) ? (unsigned int)k : (unsigned int)((int)p.n_grid + k);
    modes_out[gid] = c_scale(grid_fft[b * p.n_grid + g_idx], inv_phi[idx]);
}

extern "C" __global__ __launch_bounds__(256) void nufft_pad_deconvolve_1d_batched(
    const Cplx* modes_in,
    const RealT* inv_phi,
    Cplx* grid_out,
    NufftDeconvBatchedParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n_modes) { return; }
    unsigned int b = gid / p.n_modes;
    unsigned int idx = gid - b * p.n_modes;
    int half_m = (int)(p.n_modes / 2u);
    int k = (int)idx - half_m;
    unsigned int g_idx = (k >= 0) ? (unsigned int)k : (unsigned int)((int)p.n_grid + k);
    grid_out[b * p.n_grid + g_idx] = c_scale(modes_in[gid], inv_phi[idx]);
}

extern "C" __global__ __launch_bounds__(256) void nufft_interp_1d_batched(
    const Cplx* grid,
    const double* x_coords,
    Cplx* out,
    NufftBatched1dParams p)
{
    unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.n_pts) { return; }
    const double TWO_PI = 6.28318530717958647692528676655900577;
    double u = x_coords[j] * ((double)p.n_grid / TWO_PI);
    u = u - floor(u / (double)p.n_grid) * (double)p.n_grid;
    int half_w = (int)(p.width / 2u);
    int i0 = (int)floor(u) - half_w + 1;

#ifdef FURRIER_IS_F32
    float inv_hw = 2.0f / (float)p.width;
    float beta_f = (float)p.beta;
    float uf = (float)u;
    float w_arr[24];
    unsigned int idx_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        float z = ((float)gi - uf) * inv_hw;
        float arg = 1.0f - z * z;
        w_arr[t] = (arg > 0.0f) ? expf(beta_f * (sqrtf(arg) - 1.0f)) : 0.0f;
        int wrapped = gi % (int)p.n_grid;
        idx_arr[t] = (unsigned int)((wrapped < 0) ? (wrapped + (int)p.n_grid) : wrapped);
    }
    for (unsigned int b = 0u; b < p.batch; ++b) {
        Cplx acc = c_zero();
        unsigned int gbase = b * p.n_grid;
        for (unsigned int t = 0u; t < p.width; ++t) {
            float w = w_arr[t];
            if (w != 0.0f) {
                acc = c_add(acc, c_scale(grid[gbase + idx_arr[t]], w));
            }
        }
        out[b * p.n_pts + j] = acc;
    }
#else
    double inv_hw = 2.0 / (double)p.width;
    double w_arr[24];
    unsigned int idx_arr[24];
    for (unsigned int t = 0u; t < p.width; ++t) {
        int gi = i0 + (int)t;
        double z = ((double)gi - u) * inv_hw;
        double arg = 1.0 - z * z;
        w_arr[t] = (arg > 0.0) ? exp(p.beta * (sqrt(arg) - 1.0)) : 0.0;
        int wrapped = gi % (int)p.n_grid;
        idx_arr[t] = (unsigned int)((wrapped < 0) ? (wrapped + (int)p.n_grid) : wrapped);
    }
    for (unsigned int b = 0u; b < p.batch; ++b) {
        double acc_re = 0.0;
        double acc_im = 0.0;
        unsigned int gbase = b * p.n_grid;
        for (unsigned int t = 0u; t < p.width; ++t) {
            double w = w_arr[t];
            if (w != 0.0) {
                Cplx g = grid[gbase + idx_arr[t]];
                acc_re = fma(r_to_f64(c_re(g)), w, acc_re);
                acc_im = fma(r_to_f64(c_im(g)), w, acc_im);
            }
        }
        out[b * p.n_pts + j] = c_make(r_from_f64(acc_re), r_from_f64(acc_im));
    }
#endif
}
