// ---- Bank-conflict-padded index maps for Apple Silicon 32-bank threadgroup SRAM ----

inline uint tg_pad_f32(uint i) {
    return i + (i >> 4);
}

inline uint tg_pad_ds(uint i) {
    return i + (i >> 3);
}

// Single-pass bank-conflict-padded threadgroup-SRAM radix-2 FP32 FFT (power-of-two N <= 1024).
kernel void fft_tg_radix2_f32(
    device float2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgRadix2Params& p [[buffer(2)]],
    threadgroup float2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint half_n = n >> 1;
    uint base = bid * n;
    uint shift = 32u - p.log2_n;

    uint idx0 = tid;
    uint idx1 = tid + half_n;
    sdata[tg_pad_f32(metal::reverse_bits(idx0) >> shift)] = data[base + idx0];
    sdata[tg_pad_f32(metal::reverse_bits(idx1) >> shift)] = data[base + idx1];

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint stage = 0; stage < p.log2_n; ++stage) {
        uint half_len = 1u << stage;
        uint step = half_len << 1;
        uint group = tid >> stage;
        uint j = tid & (half_len - 1u);
        uint i0 = group * step + j;
        uint i1 = i0 + half_len;

        float2 w = twiddles[half_len + j];
        if (p.inverse != 0u) {
            w.y = -w.y;
        }

        uint p0 = tg_pad_f32(i0);
        uint p1 = tg_pad_f32(i1);
        float2 u = sdata[p0];
        float2 v = c_mul(sdata[p1], w);

        sdata[p0] = u + v;
        sdata[p1] = u - v;

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    float s = p.scale;
    data[base + idx0] = sdata[tg_pad_f32(idx0)] * s;
    data[base + idx1] = sdata[tg_pad_f32(idx1)] * s;
}

// Single-pass bank-conflict-padded threadgroup-SRAM radix-2 double-single FFT (power-of-two N <= 1024).
kernel void fft_tg_radix2_ds(
    device float4* data [[buffer(0)]],
    device const float4* twiddles [[buffer(1)]],
    constant TgRadix2DsParams& p [[buffer(2)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint half_n = n >> 1;
    uint base = bid * n;
    uint shift = 32u - p.log2_n;

    uint idx0 = tid;
    uint idx1 = tid + half_n;
    sdata[tg_pad_ds(metal::reverse_bits(idx0) >> shift)] = data[base + idx0];
    sdata[tg_pad_ds(metal::reverse_bits(idx1) >> shift)] = data[base + idx1];

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint stage = 0; stage < p.log2_n; ++stage) {
        uint half_len = 1u << stage;
        uint step = half_len << 1;
        uint group = tid >> stage;
        uint j = tid & (half_len - 1u);
        uint i0 = group * step + j;
        uint i1 = i0 + half_len;

        float4 w = twiddles[half_len + j];
        if (p.inverse != 0u) {
            w = cds_conj(w);
        }

        uint p0 = tg_pad_ds(i0);
        uint p1 = tg_pad_ds(i1);
        float4 u = sdata[p0];
        float4 v = cds_mul(sdata[p1], w);

        sdata[p0] = cds_add(u, v);
        sdata[p1] = cds_sub(u, v);

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    float2 s = float2(p.scale_hi, p.scale_lo);
    data[base + idx0] = cds_scale(sdata[tg_pad_ds(idx0)], s);
    data[base + idx1] = cds_scale(sdata[tg_pad_ds(idx1)], s);
}

// Single-pass mixed-radix 7-smooth threadgroup-SRAM FP32 FFT (N <= 1024, up to 8 stages, zero global scratch).
kernel void fft_tg_mixed_f32(
    device float2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgMixedParams& p [[buffer(2)]],
    threadgroup float2* sbuf [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint base = bid * n;
    bool inv = (p.inverse != 0u);

    for (uint i = tid; i < n; i += tg_size) {
        sbuf[i] = data[base + i];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint src_off = 0u;
    uint dst_off = n;

    for (uint st = 0u; st < p.num_stages; ++st) {
        uint r = p.radices[st];
        uint m = p.ms[st];
        uint q = p.qs[st];
        uint tw_off = p.tw_offsets[st];
        uint mq = m * q;
        uint bf = n / r;

        for (uint idx = tid; idx < bf; idx += tg_size) {
            uint j = idx / q;
            uint lane = idx - j * q;
            uint sbase = src_off + j * (r * q) + lane;
            uint dbase = dst_off + j * q + lane;

            if (r == 2u) {
                float2 w1 = twiddles[tw_off + j];
                if (inv) { w1.y = -w1.y; }

                float2 out[2];
                bfly2_f32(sbuf[sbase], c_mul(sbuf[sbase + q], w1), out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
            } else if (r == 3u) {
                uint tw_i = tw_off + 2u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; }

                float2 out[3];
                bfly3_f32(sbuf[sbase], c_mul(sbuf[sbase + q], w1), c_mul(sbuf[sbase + 2u * q], w2), inv, out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
            } else if (r == 4u) {
                uint tw_i = tw_off + 3u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }

                float2 out[4];
                bfly4_f32(
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
            } else if (r == 5u) {
                uint tw_i = tw_off + 4u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                float2 w4 = twiddles[tw_i + 3u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; w4.y = -w4.y; }

                float2 out[5];
                bfly5_f32(
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    c_mul(sbuf[sbase + 4u * q], w4),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
            } else if (r == 7u) {
                uint tw_i = tw_off + 6u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                float2 w4 = twiddles[tw_i + 3u];
                float2 w5 = twiddles[tw_i + 4u];
                float2 w6 = twiddles[tw_i + 5u];

                if (inv) {
                    w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y;
                    w4.y = -w4.y; w5.y = -w5.y; w6.y = -w6.y;
                }

                float2 out[7];
                bfly7_f32(
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    c_mul(sbuf[sbase + 4u * q], w4),
                    c_mul(sbuf[sbase + 5u * q], w5),
                    c_mul(sbuf[sbase + 6u * q], w6),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
                sbuf[dbase + 5u * mq] = out[5];
                sbuf[dbase + 6u * mq] = out[6];
            } else {
                uint tw_i = tw_off + 7u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                float2 w4 = twiddles[tw_i + 3u];
                float2 w5 = twiddles[tw_i + 4u];
                float2 w6 = twiddles[tw_i + 5u];
                float2 w7 = twiddles[tw_i + 6u];

                if (inv) {
                    w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y;
                    w4.y = -w4.y; w5.y = -w5.y; w6.y = -w6.y; w7.y = -w7.y;
                }

                float2 out[8];
                bfly8_f32(
                    sbuf[sbase],
                    c_mul(sbuf[sbase + q], w1),
                    c_mul(sbuf[sbase + 2u * q], w2),
                    c_mul(sbuf[sbase + 3u * q], w3),
                    c_mul(sbuf[sbase + 4u * q], w4),
                    c_mul(sbuf[sbase + 5u * q], w5),
                    c_mul(sbuf[sbase + 6u * q], w6),
                    c_mul(sbuf[sbase + 7u * q], w7),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
                sbuf[dbase + 5u * mq] = out[5];
                sbuf[dbase + 6u * mq] = out[6];
                sbuf[dbase + 7u * mq] = out[7];
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    float s = p.scale_hi;
    for (uint i = tid; i < n; i += tg_size) {
        data[base + i] = sbuf[src_off + i] * s;
    }
}

// Single-pass mixed-radix 7-smooth threadgroup-SRAM double-single FFT (N <= 512, up to 8 stages).
kernel void fft_tg_mixed_ds(
    device float4* data [[buffer(0)]],
    device const float4* twiddles [[buffer(1)]],
    constant TgMixedParams& p [[buffer(2)]],
    threadgroup float4* sbuf [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint base = bid * n;
    bool inv = (p.inverse != 0u);

    for (uint i = tid; i < n; i += tg_size) {
        sbuf[i] = data[base + i];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint src_off = 0u;
    uint dst_off = n;

    for (uint st = 0u; st < p.num_stages; ++st) {
        uint r = p.radices[st];
        uint m = p.ms[st];
        uint q = p.qs[st];
        uint tw_off = p.tw_offsets[st];
        uint mq = m * q;
        uint bf = n / r;

        for (uint idx = tid; idx < bf; idx += tg_size) {
            uint j = idx / q;
            uint lane = idx - j * q;
            uint sbase = src_off + j * (r * q) + lane;
            uint dbase = dst_off + j * q + lane;

            if (r == 2u) {
                float4 w1 = twiddles[tw_off + j];
                if (inv) { w1 = cds_conj(w1); }

                float4 out[2];
                bfly2_ds(sbuf[sbase], cds_mul(sbuf[sbase + q], w1), out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
            } else if (r == 3u) {
                uint tw_i = tw_off + 2u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); }

                float4 out[3];
                bfly3_ds(sbuf[sbase], cds_mul(sbuf[sbase + q], w1), cds_mul(sbuf[sbase + 2u * q], w2), inv, out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
            } else if (r == 4u) {
                uint tw_i = tw_off + 3u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3); }

                float4 out[4];
                bfly4_ds(
                    sbuf[sbase],
                    cds_mul(sbuf[sbase + q], w1),
                    cds_mul(sbuf[sbase + 2u * q], w2),
                    cds_mul(sbuf[sbase + 3u * q], w3),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
            } else if (r == 5u) {
                uint tw_i = tw_off + 4u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                float4 w4 = twiddles[tw_i + 3u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3); w4 = cds_conj(w4); }

                float4 out[5];
                bfly5_ds(
                    sbuf[sbase],
                    cds_mul(sbuf[sbase + q], w1),
                    cds_mul(sbuf[sbase + 2u * q], w2),
                    cds_mul(sbuf[sbase + 3u * q], w3),
                    cds_mul(sbuf[sbase + 4u * q], w4),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
            } else if (r == 7u) {
                uint tw_i = tw_off + 6u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                float4 w4 = twiddles[tw_i + 3u];
                float4 w5 = twiddles[tw_i + 4u];
                float4 w6 = twiddles[tw_i + 5u];

                if (inv) {
                    w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3);
                    w4 = cds_conj(w4); w5 = cds_conj(w5); w6 = cds_conj(w6);
                }

                float4 out[7];
                bfly7_ds(
                    sbuf[sbase],
                    cds_mul(sbuf[sbase + q], w1),
                    cds_mul(sbuf[sbase + 2u * q], w2),
                    cds_mul(sbuf[sbase + 3u * q], w3),
                    cds_mul(sbuf[sbase + 4u * q], w4),
                    cds_mul(sbuf[sbase + 5u * q], w5),
                    cds_mul(sbuf[sbase + 6u * q], w6),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
                sbuf[dbase + 5u * mq] = out[5];
                sbuf[dbase + 6u * mq] = out[6];
            } else {
                uint tw_i = tw_off + 7u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                float4 w4 = twiddles[tw_i + 3u];
                float4 w5 = twiddles[tw_i + 4u];
                float4 w6 = twiddles[tw_i + 5u];
                float4 w7 = twiddles[tw_i + 6u];

                if (inv) {
                    w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3);
                    w4 = cds_conj(w4); w5 = cds_conj(w5); w6 = cds_conj(w6); w7 = cds_conj(w7);
                }

                float4 out[8];
                bfly8_ds(
                    sbuf[sbase],
                    cds_mul(sbuf[sbase + q], w1),
                    cds_mul(sbuf[sbase + 2u * q], w2),
                    cds_mul(sbuf[sbase + 3u * q], w3),
                    cds_mul(sbuf[sbase + 4u * q], w4),
                    cds_mul(sbuf[sbase + 5u * q], w5),
                    cds_mul(sbuf[sbase + 6u * q], w6),
                    cds_mul(sbuf[sbase + 7u * q], w7),
                    inv,
                    out);

                sbuf[dbase] = out[0];
                sbuf[dbase + mq] = out[1];
                sbuf[dbase + 2u * mq] = out[2];
                sbuf[dbase + 3u * mq] = out[3];
                sbuf[dbase + 4u * mq] = out[4];
                sbuf[dbase + 5u * mq] = out[5];
                sbuf[dbase + 6u * mq] = out[6];
                sbuf[dbase + 7u * mq] = out[7];
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    float2 s = float2(p.scale_hi, p.scale_lo);
    for (uint i = tid; i < n; i += tg_size) {
        data[base + i] = cds_scale(sbuf[src_off + i], s);
    }
}
