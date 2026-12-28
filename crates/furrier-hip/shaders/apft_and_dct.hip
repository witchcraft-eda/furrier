// ---- Coalesced APFT Batch Kernels (synth stored as num_dof x num_samples; analysis as num_samples x num_dof) ----

extern "C" __global__ __launch_bounds__(256) void apft_inverse_batch(
    const RealT* synth_col_major,
    const Cplx* spec_in,
    RealT* time_out,
    ApftBatchParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_samples) { return; }
    unsigned int b = gid / p.num_samples;
    unsigned int n = gid - b * p.num_samples;
    unsigned int spec_off = b * p.num_tones;

    RealT acc = r_mul(synth_col_major[n], c_re(spec_in[spec_off]));
    for (unsigned int k = 1u; k < p.num_tones; ++k) {
        Cplx ck = spec_in[spec_off + k];
        acc = r_add(acc, r_mul(synth_col_major[(2u * k - 1u) * p.num_samples + n], c_re(ck)));
        acc = r_add(acc, r_mul(synth_col_major[(2u * k) * p.num_samples + n], c_im(ck)));
    }
    time_out[gid] = acc;
}

extern "C" __global__ __launch_bounds__(256) void apft_forward_batch(
    const RealT* analysis_col_major,
    const RealT* time_in,
    Cplx* spec_out,
    ApftBatchParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_tones) { return; }
    unsigned int b = gid / p.num_tones;
    unsigned int k = gid - b * p.num_tones;
    unsigned int time_off = b * p.num_samples;

    if (k == 0u) {
        RealT acc = r_zero();
        for (unsigned int n = 0u; n < p.num_samples; ++n) {
            acc = r_add(acc, r_mul(analysis_col_major[n * p.num_dof], time_in[time_off + n]));
        }
        spec_out[gid] = c_make(acc, r_zero());
    } else {
        unsigned int col_re = 2u * k - 1u;
        unsigned int col_im = 2u * k;
        RealT acc_re = r_zero();
        RealT acc_im = r_zero();
        for (unsigned int n = 0u; n < p.num_samples; ++n) {
            RealT xn = time_in[time_off + n];
            unsigned int row_off = n * p.num_dof;
            acc_re = r_add(acc_re, r_mul(analysis_col_major[row_off + col_re], xn));
            acc_im = r_add(acc_im, r_mul(analysis_col_major[row_off + col_im], xn));
        }
        spec_out[gid] = c_make(acc_re, acc_im);
    }
}

// ---- 32x32 Bank-Conflict-Free Real Matrix Transpose & Batched DCT/DST Types I-IV ----

extern "C" __global__ __launch_bounds__(256)
void transpose_real_2d(const RealT* src, RealT* dst, TransposeParams p) {
#ifdef FURRIER_IS_F32
    __shared__ float tile[32][33];
#elif defined(FURRIER_IS_DS)
    __shared__ float tile_hi[32][33];
    __shared__ float tile_lo[32][33];
#else
    __shared__ double tile[32][33];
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
            RealT v = src[mat_off + y * p.cols + x];
#ifdef FURRIER_IS_DS
            tile_hi[threadIdx.y + j][threadIdx.x] = v.x;
            tile_lo[threadIdx.y + j][threadIdx.x] = v.y;
#else
            tile[threadIdx.y + j][threadIdx.x] = v;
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
#ifdef FURRIER_IS_DS
            RealT v = ds_make(tile_hi[threadIdx.x][threadIdx.y + j], tile_lo[threadIdx.x][threadIdx.y + j]);
#else
            RealT v = tile[threadIdx.x][threadIdx.y + j];
#endif
            dst[mat_off + oy * p.rows + ox] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void dct1_reflect(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    unsigned int m2 = 2u * (p.n - 1u);
    unsigned int out_base = b * m2;
    RealT v = src[gid];
    if (i == 0u || i == p.n - 1u) {
        RealT s0 = r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64);
        dst[out_base + i] = r_mul(v, s0);
    } else {
        dst[out_base + i] = v;
        dst[out_base + m2 - i] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void dct1_extract(const Cplx* spec, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int k = gid % p.n;
    RealT s = (k == 0u || k == p.n - 1u)
        ? r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64)
        : r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = r_mul(c_re(spec[gid]), s);
}

extern "C" __global__ __launch_bounds__(256) void dst1_reflect(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    unsigned int m2 = 2u * (p.n + 1u);
    unsigned int out_base = b * m2;
    if (i == 0u) {
        dst[out_base] = r_zero();
        dst[out_base + p.n + 1u] = r_zero();
    }
    RealT v = src[gid];
    dst[out_base + i + 1u] = v;
    dst[out_base + m2 - (i + 1u)] = r_neg(v);
}

extern "C" __global__ __launch_bounds__(256) void dst1_extract(const Cplx* spec, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    dst[gid] = r_mul(c_im(spec[b * p.spec_len + k + 1u]), s);
}

extern "C" __global__ __launch_bounds__(256) void dct2_reorder(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    RealT v = src[gid];
    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = r_neg(v);
    }
    unsigned int dst_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    dst[b * p.n + dst_idx] = v;
}

extern "C" __global__ __launch_bounds__(256) void dct2_post(const Cplx* spec, RealT* dst, const Cplx* twiddles, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int in_base = b * p.spec_len;
    unsigned int out_base = b * p.n;
    bool is_dst = (p.flags & 1u) != 0u;
    RealT two = r_from_ds_const(2.0f, 0.0f, 2.0);

    if (k == 0u) {
        RealT s0 = r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64);
        RealT y0 = r_mul(r_mul(two, c_re(spec[in_base])), s0);
        dst[out_base + (is_dst ? (p.n - 1u) : 0u)] = y0;
        return;
    }

    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    Cplx prod = c_mul(spec[in_base + k], twiddles[k]);
    RealT yk = r_mul(r_mul(two, c_re(prod)), sc);
    dst[out_base + (is_dst ? (p.n - 1u - k) : k)] = yk;

    if (2u * k != p.n) {
        RealT ynk = r_mul(r_mul(r_neg(two), c_im(prod)), sc);
        dst[out_base + (is_dst ? (k - 1u) : (p.n - k))] = ynk;
    }
}

extern "C" __global__ __launch_bounds__(256) void dct3_pre(const RealT* src, Cplx* spec, const Cplx* twiddles, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int k = gid - b * p.spec_len;
    unsigned int in_base = b * p.n;
    unsigned int out_base = b * p.spec_len;
    bool is_dst = (p.flags & 1u) != 0u;

    if (k == 0u) {
        unsigned int i0 = is_dst ? (p.n - 1u) : 0u;
        RealT s0 = r_from_params(p.scale0_hi, p.scale0_lo, p.scale0_f64);
        spec[out_base] = c_make(r_mul(src[in_base + i0], s0), r_zero());
        return;
    }

    unsigned int ik = is_dst ? (p.n - 1u - k) : k;
    unsigned int ink = is_dst ? (k - 1u) : (p.n - k);
    Cplx z = c_make(src[in_base + ik], r_neg(src[in_base + ink]));
    spec[out_base + k] = c_mul(z, twiddles[k]);
}

extern "C" __global__ __launch_bounds__(256) void dct3_unreorder(const RealT* src, RealT* dst, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int i = gid - b * p.n;
    unsigned int src_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    RealT v = r_mul(src[b * p.n + src_idx], sc);
    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = r_neg(v);
    }
    dst[gid] = v;
}

extern "C" __global__ __launch_bounds__(256) void dct4_even_pre(const RealT* src, Cplx* dst, const Cplx* pre_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int m = gid - b * p.spec_len;
    unsigned int in_base = b * p.n;
    RealT a = src[in_base + 2u * m];
    RealT bv = src[in_base + (p.n - 1u - 2u * m)];
    if ((p.flags & 1u) != 0u) { bv = r_neg(bv); }
    dst[gid] = c_mul(c_make(a, bv), pre_tw[m]);
}

extern "C" __global__ __launch_bounds__(256) void dct4_even_post(const Cplx* src, RealT* dst, const Cplx* post_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int r = gid - b * p.spec_len;
    unsigned int out_base = b * p.n;
    Cplx w = c_mul(src[gid], post_tw[r]);
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    RealT y0 = r_mul(c_re(w), sc);
    RealT y1 = r_neg(r_mul(c_im(w), sc));
    if ((p.flags & 1u) != 0u) {
        dst[out_base + (p.n - 1u - 2u * r)] = y0;
        dst[out_base + 2u * r] = y1;
    } else {
        dst[out_base + 2u * r] = y0;
        dst[out_base + (p.n - 1u - 2u * r)] = y1;
    }
}

extern "C" __global__ __launch_bounds__(256) void dct4_odd_pre(const RealT* src, Cplx* dst, const Cplx* pre_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int b = gid / p.spec_len;
    unsigned int i = gid - b * p.spec_len;
    if (i < p.n) {
        RealT v = src[b * p.n + i];
        if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) { v = r_neg(v); }
        dst[gid] = c_scale(pre_tw[i], v);
    } else {
        dst[gid] = c_zero();
    }
}

extern "C" __global__ __launch_bounds__(256) void dct4_odd_post(const Cplx* src, RealT* dst, const Cplx* post_tw, DctParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.n) { return; }
    unsigned int b = gid / p.n;
    unsigned int k = gid - b * p.n;
    Cplx w = c_mul(src[b * p.spec_len + k], post_tw[k]);
    RealT sc = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    unsigned int out_idx = ((p.flags & 1u) != 0u) ? (p.n - 1u - k) : k;
    dst[b * p.n + out_idx] = r_mul(c_re(w), sc);
}
