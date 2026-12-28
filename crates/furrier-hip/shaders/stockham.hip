// ---- Single-pass 32-bank conflict-free SoA LDS mixed-radix (radix-8/4/2/3/5/7) batched 1D FFT ----
extern "C" __global__ __launch_bounds__(256) void fft_lds_mixed(
    Cplx* data,
    const Cplx* twiddles,
    LdsMixedParams p)
{
    extern __shared__ unsigned char smem_raw[];

    unsigned int bid = blockIdx.x;
    if (bid >= p.batch) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    unsigned int n = p.n;
    unsigned int p_cap = (pad32(2u * n) + 15u) & ~15u;
    unsigned int base = bid * n;
    bool inv = (p.inverse != 0u);

    for (unsigned int i = tid; i < n; i += tgs) {
        lds_store(smem_raw, p_cap, i, data[base + i]);
    }
    __syncthreads();

    unsigned int src_off = 0u;
    unsigned int dst_off = n;

    for (unsigned int st = 0u; st < p.num_stages; ++st) {
        unsigned int r = p.radices[st];
        unsigned int m = p.ms[st];
        unsigned int q = p.qs[st];
        unsigned int tw_off = p.tw_offsets[st];
        unsigned int mq = m * q;
        unsigned int bf = n / r;

        for (unsigned int idx = tid; idx < bf; idx += tgs) {
            unsigned int j = idx / q;
            unsigned int lane = idx - j * q;
            unsigned int sbase = src_off + j * (r * q) + lane;
            unsigned int dbase = dst_off + j * q + lane;

            if (r == 8u) {
                unsigned int tw_i = tw_off + 7u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                Cplx w5 = twiddles[tw_i + 4u];
                Cplx w6 = twiddles[tw_i + 5u];
                Cplx w7 = twiddles[tw_i + 6u];
                if (inv) {
                    w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4);
                    w5 = c_conj(w5); w6 = c_conj(w6); w7 = c_conj(w7);
                }
                Cplx out[8];
                bfly8(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 4u * q), w4),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 5u * q), w5),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 6u * q), w6),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 7u * q), w7),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
                lds_store(smem_raw, p_cap, dbase + 4u * mq, out[4]);
                lds_store(smem_raw, p_cap, dbase + 5u * mq, out[5]);
                lds_store(smem_raw, p_cap, dbase + 6u * mq, out[6]);
                lds_store(smem_raw, p_cap, dbase + 7u * mq, out[7]);
            } else if (r == 4u) {
                unsigned int tw_i = tw_off + 3u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); }
                Cplx out[4];
                bfly4(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
            } else if (r == 2u) {
                Cplx w1 = twiddles[tw_off + j];
                if (inv) { w1 = c_conj(w1); }
                Cplx out[2];
                bfly2(lds_load(smem_raw, p_cap, sbase), c_mul(lds_load(smem_raw, p_cap, sbase + q), w1), out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
            } else if (r == 3u) {
                unsigned int tw_i = tw_off + 2u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); }
                Cplx out[3];
                bfly3(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
            } else if (r == 5u) {
                unsigned int tw_i = tw_off + 4u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4); }
                Cplx out[5];
                bfly5(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 4u * q), w4),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
                lds_store(smem_raw, p_cap, dbase + 4u * mq, out[4]);
            } else {
                unsigned int tw_i = tw_off + 6u * j;
                Cplx w1 = twiddles[tw_i];
                Cplx w2 = twiddles[tw_i + 1u];
                Cplx w3 = twiddles[tw_i + 2u];
                Cplx w4 = twiddles[tw_i + 3u];
                Cplx w5 = twiddles[tw_i + 4u];
                Cplx w6 = twiddles[tw_i + 5u];
                if (inv) {
                    w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3);
                    w4 = c_conj(w4); w5 = c_conj(w5); w6 = c_conj(w6);
                }
                Cplx out[7];
                bfly7(
                    lds_load(smem_raw, p_cap, sbase),
                    c_mul(lds_load(smem_raw, p_cap, sbase + q), w1),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 2u * q), w2),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 3u * q), w3),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 4u * q), w4),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 5u * q), w5),
                    c_mul(lds_load(smem_raw, p_cap, sbase + 6u * q), w6),
                    inv, out);
                lds_store(smem_raw, p_cap, dbase, out[0]);
                lds_store(smem_raw, p_cap, dbase + mq, out[1]);
                lds_store(smem_raw, p_cap, dbase + 2u * mq, out[2]);
                lds_store(smem_raw, p_cap, dbase + 3u * mq, out[3]);
                lds_store(smem_raw, p_cap, dbase + 4u * mq, out[4]);
                lds_store(smem_raw, p_cap, dbase + 5u * mq, out[5]);
                lds_store(smem_raw, p_cap, dbase + 6u * mq, out[6]);
            }
        }

        __syncthreads();
        unsigned int tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    for (unsigned int i = tid; i < n; i += tgs) {
        data[base + i] = c_scale(lds_load(smem_raw, p_cap, src_off + i), s);
    }
}

// ---- Global Stockham kernels (radices 2, 3, 4, 5, 7, 8) ----

extern "C" __global__ __launch_bounds__(256) void stockham_r2(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int half_n = p.n >> 1;
    if (gid >= p.batch * half_n) { return; }
    unsigned int b = gid / half_n;
    unsigned int idx = gid - b * half_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (2u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    Cplx w1 = twiddles[p.tw_offset + j];
    if (p.inverse != 0u) { w1 = c_conj(w1); }
    Cplx out[2];
    bfly2(src[sbase], c_mul(src[sbase + p.q], w1), out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
}

extern "C" __global__ __launch_bounds__(256) void stockham_r3(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int third_n = p.n / 3u;
    if (gid >= p.batch * third_n) { return; }
    unsigned int b = gid / third_n;
    unsigned int idx = gid - b * third_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (3u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 2u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); }
    Cplx out[3];
    bfly3(src[sbase], c_mul(src[sbase + p.q], w1), c_mul(src[sbase + 2u * p.q], w2), inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
}

extern "C" __global__ __launch_bounds__(256) void stockham_r4(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int q_n = p.n >> 2;
    if (gid >= p.batch * q_n) { return; }
    unsigned int b = gid / q_n;
    unsigned int idx = gid - b * q_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (4u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 3u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); }
    Cplx out[4];
    bfly4(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
}

extern "C" __global__ __launch_bounds__(256) void stockham_r5(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int fifth_n = p.n / 5u;
    if (gid >= p.batch * fifth_n) { return; }
    unsigned int b = gid / fifth_n;
    unsigned int idx = gid - b * fifth_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (5u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 4u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    Cplx w4 = twiddles[tw_i + 3u];
    if (inv) { w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4); }
    Cplx out[5];
    bfly5(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
}

extern "C" __global__ __launch_bounds__(256) void stockham_r7(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int seventh_n = p.n / 7u;
    if (gid >= p.batch * seventh_n) { return; }
    unsigned int b = gid / seventh_n;
    unsigned int idx = gid - b * seventh_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (7u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 6u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    Cplx w4 = twiddles[tw_i + 3u];
    Cplx w5 = twiddles[tw_i + 4u];
    Cplx w6 = twiddles[tw_i + 5u];
    if (inv) {
        w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3);
        w4 = c_conj(w4); w5 = c_conj(w5); w6 = c_conj(w6);
    }
    Cplx out[7];
    bfly7(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        c_mul(src[sbase + 5u * p.q], w5),
        c_mul(src[sbase + 6u * p.q], w6),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
    dst[dbase + 5u * mq] = out[5];
    dst[dbase + 6u * mq] = out[6];
}

extern "C" __global__ __launch_bounds__(256) void stockham_r8(
    const Cplx* src, Cplx* dst, const Cplx* twiddles, StockhamParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int eighth_n = p.n >> 3;
    if (gid >= p.batch * eighth_n) { return; }
    unsigned int b = gid / eighth_n;
    unsigned int idx = gid - b * eighth_n;
    unsigned int j = idx / p.q;
    unsigned int lane = idx - j * p.q;
    unsigned int sbase = b * p.n + j * (8u * p.q) + lane;
    unsigned int dbase = b * p.n + j * p.q + lane;
    unsigned int mq = p.m * p.q;
    bool inv = (p.inverse != 0u);
    unsigned int tw_i = p.tw_offset + 7u * j;
    Cplx w1 = twiddles[tw_i];
    Cplx w2 = twiddles[tw_i + 1u];
    Cplx w3 = twiddles[tw_i + 2u];
    Cplx w4 = twiddles[tw_i + 3u];
    Cplx w5 = twiddles[tw_i + 4u];
    Cplx w6 = twiddles[tw_i + 5u];
    Cplx w7 = twiddles[tw_i + 6u];
    if (inv) {
        w1 = c_conj(w1); w2 = c_conj(w2); w3 = c_conj(w3); w4 = c_conj(w4);
        w5 = c_conj(w5); w6 = c_conj(w6); w7 = c_conj(w7);
    }
    Cplx out[8];
    bfly8(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        c_mul(src[sbase + 5u * p.q], w5),
        c_mul(src[sbase + 6u * p.q], w6),
        c_mul(src[sbase + 7u * p.q], w7),
        inv, out);
    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
    dst[dbase + 5u * mq] = out[5];
    dst[dbase + 6u * mq] = out[6];
    dst[dbase + 7u * mq] = out[7];
}
