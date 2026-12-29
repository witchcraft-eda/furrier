// ---- Zero-bank-conflict XOR-swizzled index maps for Apple Silicon 32-bank SRAM ----

// Zero-overhead bijections on 0..2^k achieving literal 0 bank conflicts across every radix-2
// stage (`N <= 1024`) on Apple Silicon 32-bank threadgroup SRAM with zero extra SRAM bytes.
inline uint tg_swizzle_r2_f32(uint i) {
    return i ^ (((i >> 4) & 1u) * 0xFu);
}

inline uint tg_swizzle_r2_ds(uint i) {
    return i ^ (((i >> 3) & 1u) * 7u);
}

// Zero-overhead GF(2) bijections on 0..2^k achieving literal 0 bank conflicts across every
// radix-4/8 butterfly stage AND bit-reversal load up to N = 4096 FP32 and N = 2048 DS in 32 KiB SRAM.
inline uint tg_swizzle_f32(uint i) {
    uint hi = i >> 4;
    return i ^ (((hi << 1) ^ (hi << 2) ^ (hi >> 1) ^ (hi >> 5)) & 0xFu);
}

inline uint tg_swizzle_ds(uint i) {
    uint hi = i >> 3;
    return i ^ ((hi ^ (hi << 1) ^ (hi >> 3) ^ (hi >> 6)) & 7u);
}

// Bank-conflict-breaking padded index maps for mixed-radix (non-power-of-two) SRAM buffers.
inline uint tg_pad_f32(uint i) {
    return i + (i >> 4);
}

inline uint tg_pad_ds(uint i) {
    return i + (i >> 3);
}

// Register-blocked radix-4 / radix-8 / radix-16 DIT SRAM engine (FP32) on bit-reversed XOR-swizzled `sdata`.
inline void tg_high_radix_stages_f32(
    threadgroup float2* sdata,
    device const float2* twiddles,
    constant TgHighRadixParams& p,
    uint tid,
    uint tg_size,
    bool write_global,
    device float2* global_out,
    uint global_base)
{
    uint n = p.n;
    bool inv = (p.inverse != 0u);
    float scale = p.scale_hi;
    uint m_log2 = 0u;

    for (uint st = 0u; st < p.num_stages; ++st) {
        uint r = p.radices[st];
        uint r_log2 = (r == 16u) ? 4u : ((r == 8u) ? 3u : 2u);
        uint m = 1u << m_log2;
        uint m_mask = m - 1u;
        uint rm_log2 = m_log2 + r_log2;
        uint tw_step = n >> rm_log2;
        uint bf_count = n >> r_log2;
        bool is_last = (st + 1u == p.num_stages);

        if (r == 16u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x[16];
                x[0] = sdata[tg_swizzle_f32(g)];
                x[1] = sdata[tg_swizzle_f32(g + (m << 3))];
                x[2] = sdata[tg_swizzle_f32(g + (m << 2))];
                x[3] = sdata[tg_swizzle_f32(g + 12u * m)];
                x[4] = sdata[tg_swizzle_f32(g + (m << 1))];
                x[5] = sdata[tg_swizzle_f32(g + 10u * m)];
                x[6] = sdata[tg_swizzle_f32(g + 6u * m)];
                x[7] = sdata[tg_swizzle_f32(g + 14u * m)];
                x[8] = sdata[tg_swizzle_f32(g + m)];
                x[9] = sdata[tg_swizzle_f32(g + 9u * m)];
                x[10] = sdata[tg_swizzle_f32(g + 5u * m)];
                x[11] = sdata[tg_swizzle_f32(g + 13u * m)];
                x[12] = sdata[tg_swizzle_f32(g + 3u * m)];
                x[13] = sdata[tg_swizzle_f32(g + 11u * m)];
                x[14] = sdata[tg_swizzle_f32(g + 7u * m)];
                x[15] = sdata[tg_swizzle_f32(g + 15u * m)];

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    for (uint q = 1u; q < 16u; ++q) {
                        float2 wq = twiddles[k1 * q];
                        if (inv) {
                            wq.y = -wq.y;
                        }
                        x[q] = c_mul(x[q], wq);
                    }
                }

                float2 out[16];
                bfly16_f32(x, inv, out);

                if (is_last && write_global) {
                    for (uint q = 0u; q < 16u; ++q) {
                        global_out[global_base + g + q * m] = out[q] * scale;
                    }
                } else {
                    for (uint q = 0u; q < 16u; ++q) {
                        sdata[tg_swizzle_f32(g + q * m)] = out[q];
                    }
                }
            }
        } else if (r == 4u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = sdata[tg_swizzle_f32(g)];
                float2 x1 = sdata[tg_swizzle_f32(g + (m << 1))];
                float2 x2 = sdata[tg_swizzle_f32(g + m)];
                float2 x3 = sdata[tg_swizzle_f32(g + 3u * m)];

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    float2 w1 = twiddles[k1];
                    float2 w2 = twiddles[k1 << 1];
                    float2 w3 = twiddles[k1 * 3u];
                    if (inv) {
                        w1.y = -w1.y;
                        w2.y = -w2.y;
                        w3.y = -w3.y;
                    }
                    x1 = c_mul(x1, w1);
                    x2 = c_mul(x2, w2);
                    x3 = c_mul(x3, w3);
                }

                float2 out[4];
                bfly4_f32(x0, x1, x2, x3, inv, out);

                if (is_last && write_global) {
                    global_out[global_base + g] = out[0] * scale;
                    global_out[global_base + g + m] = out[1] * scale;
                    global_out[global_base + g + (m << 1)] = out[2] * scale;
                    global_out[global_base + g + 3u * m] = out[3] * scale;
                } else {
                    sdata[tg_swizzle_f32(g)] = out[0];
                    sdata[tg_swizzle_f32(g + m)] = out[1];
                    sdata[tg_swizzle_f32(g + (m << 1))] = out[2];
                    sdata[tg_swizzle_f32(g + 3u * m)] = out[3];
                }
            }
        } else {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = sdata[tg_swizzle_f32(g)];
                float2 x1 = sdata[tg_swizzle_f32(g + (m << 2))];
                float2 x2 = sdata[tg_swizzle_f32(g + (m << 1))];
                float2 x3 = sdata[tg_swizzle_f32(g + 6u * m)];
                float2 x4 = sdata[tg_swizzle_f32(g + m)];
                float2 x5 = sdata[tg_swizzle_f32(g + 5u * m)];
                float2 x6 = sdata[tg_swizzle_f32(g + 3u * m)];
                float2 x7 = sdata[tg_swizzle_f32(g + 7u * m)];

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    float2 w1 = twiddles[k1];
                    float2 w2 = twiddles[k1 << 1];
                    float2 w3 = twiddles[k1 * 3u];
                    float2 w4 = twiddles[k1 << 2];
                    float2 w5 = twiddles[k1 * 5u];
                    float2 w6 = twiddles[k1 * 6u];
                    float2 w7 = twiddles[k1 * 7u];
                    if (inv) {
                        w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y;
                        w4.y = -w4.y; w5.y = -w5.y; w6.y = -w6.y; w7.y = -w7.y;
                    }
                    x1 = c_mul(x1, w1);
                    x2 = c_mul(x2, w2);
                    x3 = c_mul(x3, w3);
                    x4 = c_mul(x4, w4);
                    x5 = c_mul(x5, w5);
                    x6 = c_mul(x6, w6);
                    x7 = c_mul(x7, w7);
                }

                float2 out[8];
                bfly8_f32(x0, x1, x2, x3, x4, x5, x6, x7, inv, out);

                if (is_last && write_global) {
                    global_out[global_base + g] = out[0] * scale;
                    global_out[global_base + g + m] = out[1] * scale;
                    global_out[global_base + g + (m << 1)] = out[2] * scale;
                    global_out[global_base + g + 3u * m] = out[3] * scale;
                    global_out[global_base + g + (m << 2)] = out[4] * scale;
                    global_out[global_base + g + 5u * m] = out[5] * scale;
                    global_out[global_base + g + 6u * m] = out[6] * scale;
                    global_out[global_base + g + 7u * m] = out[7] * scale;
                } else {
                    sdata[tg_swizzle_f32(g)] = out[0];
                    sdata[tg_swizzle_f32(g + m)] = out[1];
                    sdata[tg_swizzle_f32(g + (m << 1))] = out[2];
                    sdata[tg_swizzle_f32(g + 3u * m)] = out[3];
                    sdata[tg_swizzle_f32(g + (m << 2))] = out[4];
                    sdata[tg_swizzle_f32(g + 5u * m)] = out[5];
                    sdata[tg_swizzle_f32(g + 6u * m)] = out[6];
                    sdata[tg_swizzle_f32(g + 7u * m)] = out[7];
                }
            }
        }

        if (!is_last || !write_global) {
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        m_log2 = rm_log2;
    }
}

// Register-blocked radix-4 / radix-8 DIT SRAM engine (double-single ~48-bit) on XOR-swizzled `sdata`.
inline void tg_high_radix_stages_ds(
    threadgroup float4* sdata,
    device const float4* twiddles,
    constant TgHighRadixParams& p,
    uint tid,
    uint tg_size,
    bool write_global,
    device float4* global_out,
    uint global_base)
{
    uint n = p.n;
    bool inv = (p.inverse != 0u);
    float2 scale = float2(p.scale_hi, p.scale_lo);
    bool is_unit_scale = (p.scale_hi == 1.0f && p.scale_lo == 0.0f);
    bool is_f32_scale = (p.scale_lo == 0.0f);
    uint m_log2 = 0u;

    for (uint st = 0u; st < p.num_stages; ++st) {
        uint r = p.radices[st];
        uint r_log2 = (r == 8u) ? 3u : 2u;
        uint m = 1u << m_log2;
        uint m_mask = m - 1u;
        uint rm_log2 = m_log2 + r_log2;
        uint tw_step = n >> rm_log2;
        uint bf_count = n >> r_log2;
        bool is_last = (st + 1u == p.num_stages);

        if (r == 4u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float4 x0 = sdata[tg_swizzle_ds(g)];
                float4 x1 = sdata[tg_swizzle_ds(g + (m << 1))];
                float4 x2 = sdata[tg_swizzle_ds(g + m)];
                float4 x3 = sdata[tg_swizzle_ds(g + 3u * m)];

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    float4 w1 = twiddles[k1];
                    float4 w2 = twiddles[k1 << 1];
                    float4 w3 = twiddles[k1 * 3u];
                    if (inv) {
                        w1 = cds_conj(w1);
                        w2 = cds_conj(w2);
                        w3 = cds_conj(w3);
                    }
                    x1 = cds_mul(x1, w1);
                    x2 = cds_mul(x2, w2);
                    x3 = cds_mul(x3, w3);
                }

                float4 out[4];
                bfly4_ds(x0, x1, x2, x3, inv, out);

                if (is_last && write_global) {
                    if (is_unit_scale) {
                        global_out[global_base + g] = out[0];
                        global_out[global_base + g + m] = out[1];
                        global_out[global_base + g + (m << 1)] = out[2];
                        global_out[global_base + g + 3u * m] = out[3];
                    } else if (is_f32_scale) {
                        global_out[global_base + g] = cds_scale_f32(out[0], scale.x);
                        global_out[global_base + g + m] = cds_scale_f32(out[1], scale.x);
                        global_out[global_base + g + (m << 1)] = cds_scale_f32(out[2], scale.x);
                        global_out[global_base + g + 3u * m] = cds_scale_f32(out[3], scale.x);
                    } else {
                        global_out[global_base + g] = cds_scale(out[0], scale);
                        global_out[global_base + g + m] = cds_scale(out[1], scale);
                        global_out[global_base + g + (m << 1)] = cds_scale(out[2], scale);
                        global_out[global_base + g + 3u * m] = cds_scale(out[3], scale);
                    }
                } else {
                    sdata[tg_swizzle_ds(g)] = out[0];
                    sdata[tg_swizzle_ds(g + m)] = out[1];
                    sdata[tg_swizzle_ds(g + (m << 1))] = out[2];
                    sdata[tg_swizzle_ds(g + 3u * m)] = out[3];
                }
            }
        } else {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float4 x0 = sdata[tg_swizzle_ds(g)];
                float4 x1 = sdata[tg_swizzle_ds(g + (m << 2))];
                float4 x2 = sdata[tg_swizzle_ds(g + (m << 1))];
                float4 x3 = sdata[tg_swizzle_ds(g + 6u * m)];
                float4 x4 = sdata[tg_swizzle_ds(g + m)];
                float4 x5 = sdata[tg_swizzle_ds(g + 5u * m)];
                float4 x6 = sdata[tg_swizzle_ds(g + 3u * m)];
                float4 x7 = sdata[tg_swizzle_ds(g + 7u * m)];

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    float4 w1 = twiddles[k1];
                    float4 w2 = twiddles[k1 << 1];
                    float4 w3 = twiddles[k1 * 3u];
                    float4 w4 = twiddles[k1 << 2];
                    float4 w5 = twiddles[k1 * 5u];
                    float4 w6 = twiddles[k1 * 6u];
                    float4 w7 = twiddles[k1 * 7u];
                    if (inv) {
                        w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3);
                        w4 = cds_conj(w4); w5 = cds_conj(w5); w6 = cds_conj(w6); w7 = cds_conj(w7);
                    }
                    x1 = cds_mul(x1, w1);
                    x2 = cds_mul(x2, w2);
                    x3 = cds_mul(x3, w3);
                    x4 = cds_mul(x4, w4);
                    x5 = cds_mul(x5, w5);
                    x6 = cds_mul(x6, w6);
                    x7 = cds_mul(x7, w7);
                }

                float4 out[8];
                bfly8_ds(x0, x1, x2, x3, x4, x5, x6, x7, inv, out);

                if (is_last && write_global) {
                    if (is_unit_scale) {
                        global_out[global_base + g] = out[0];
                        global_out[global_base + g + m] = out[1];
                        global_out[global_base + g + (m << 1)] = out[2];
                        global_out[global_base + g + 3u * m] = out[3];
                        global_out[global_base + g + (m << 2)] = out[4];
                        global_out[global_base + g + 5u * m] = out[5];
                        global_out[global_base + g + 6u * m] = out[6];
                        global_out[global_base + g + 7u * m] = out[7];
                    } else if (is_f32_scale) {
                        global_out[global_base + g] = cds_scale_f32(out[0], scale.x);
                        global_out[global_base + g + m] = cds_scale_f32(out[1], scale.x);
                        global_out[global_base + g + (m << 1)] = cds_scale_f32(out[2], scale.x);
                        global_out[global_base + g + 3u * m] = cds_scale_f32(out[3], scale.x);
                        global_out[global_base + g + (m << 2)] = cds_scale_f32(out[4], scale.x);
                        global_out[global_base + g + 5u * m] = cds_scale_f32(out[5], scale.x);
                        global_out[global_base + g + 6u * m] = cds_scale_f32(out[6], scale.x);
                        global_out[global_base + g + 7u * m] = cds_scale_f32(out[7], scale.x);
                    } else {
                        global_out[global_base + g] = cds_scale(out[0], scale);
                        global_out[global_base + g + m] = cds_scale(out[1], scale);
                        global_out[global_base + g + (m << 1)] = cds_scale(out[2], scale);
                        global_out[global_base + g + 3u * m] = cds_scale(out[3], scale);
                        global_out[global_base + g + (m << 2)] = cds_scale(out[4], scale);
                        global_out[global_base + g + 5u * m] = cds_scale(out[5], scale);
                        global_out[global_base + g + 6u * m] = cds_scale(out[6], scale);
                        global_out[global_base + g + 7u * m] = cds_scale(out[7], scale);
                    }
                } else {
                    sdata[tg_swizzle_ds(g)] = out[0];
                    sdata[tg_swizzle_ds(g + m)] = out[1];
                    sdata[tg_swizzle_ds(g + (m << 1))] = out[2];
                    sdata[tg_swizzle_ds(g + 3u * m)] = out[3];
                    sdata[tg_swizzle_ds(g + (m << 2))] = out[4];
                    sdata[tg_swizzle_ds(g + 5u * m)] = out[5];
                    sdata[tg_swizzle_ds(g + 6u * m)] = out[6];
                    sdata[tg_swizzle_ds(g + 7u * m)] = out[7];
                }
            }
        }

        if (!is_last || !write_global) {
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        m_log2 = rm_log2;
    }
}

// Single-pass register-blocked radix-4/8 threadgroup-SRAM FP32 FFT (power-of-two 16 <= N <= 4096).
kernel void fft_tg_high_radix_f32(
    device float2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgHighRadixParams& p [[buffer(2)]],
    threadgroup float2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint base = bid * n;
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < n; idx += tg_size) {
        sdata[tg_swizzle_f32(metal::reverse_bits(idx) >> shift)] = data[base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_f32(sdata, twiddles, p, tid, tg_size, true, data, base);
}

// Single-pass register-blocked radix-4/8 threadgroup-SRAM double-single FFT (power-of-two 16 <= N <= 2048).
kernel void fft_tg_high_radix_ds(
    device float4* data [[buffer(0)]],
    device const float4* twiddles [[buffer(1)]],
    constant TgHighRadixParams& p [[buffer(2)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint base = bid * n;
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < n; idx += tg_size) {
        sdata[tg_swizzle_ds(metal::reverse_bits(idx) >> shift)] = data[base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_ds(sdata, twiddles, p, tid, tg_size, true, data, base);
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
    sdata[tg_swizzle_r2_f32(metal::reverse_bits(idx0) >> shift)] = data[base + idx0];
    sdata[tg_swizzle_r2_f32(metal::reverse_bits(idx1) >> shift)] = data[base + idx1];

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

        uint p0 = tg_swizzle_r2_f32(i0);
        uint p1 = tg_swizzle_r2_f32(i1);
        float2 u = sdata[p0];
        float2 v = c_mul(sdata[p1], w);

        sdata[p0] = u + v;
        sdata[p1] = u - v;

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    float s = p.scale;
    data[base + idx0] = sdata[tg_swizzle_r2_f32(idx0)] * s;
    data[base + idx1] = sdata[tg_swizzle_r2_f32(idx1)] * s;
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
    sdata[tg_swizzle_r2_ds(metal::reverse_bits(idx0) >> shift)] = data[base + idx0];
    sdata[tg_swizzle_r2_ds(metal::reverse_bits(idx1) >> shift)] = data[base + idx1];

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

        uint p0 = tg_swizzle_r2_ds(i0);
        uint p1 = tg_swizzle_r2_ds(i1);
        float4 u = sdata[p0];
        float4 v = cds_mul(sdata[p1], w);

        sdata[p0] = cds_add(u, v);
        sdata[p1] = cds_sub(u, v);

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    float2 s = float2(p.scale_hi, p.scale_lo);
    data[base + idx0] = cds_scale(sdata[tg_swizzle_r2_ds(idx0)], s);
    data[base + idx1] = cds_scale(sdata[tg_swizzle_r2_ds(idx1)], s);
}

// Single-pass mixed-radix 7-smooth threadgroup-SRAM FP32 FFT (N <= 1024, up to 8 stages, zero global scratch).
// Keeps ping-pong buffer compact (`2 * N * 8 <= 16 KiB`) to sustain 2 resident threadgroups/core on Apple Silicon.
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
        sbuf[tg_pad_f32(i)] = data[base + i];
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
                bfly2_f32(sbuf[tg_pad_f32(sbase)], c_mul(sbuf[tg_pad_f32(sbase + q)], w1), out);

                sbuf[tg_pad_f32(dbase)] = out[0];
                sbuf[tg_pad_f32(dbase + mq)] = out[1];
            } else if (r == 3u) {
                uint tw_i = tw_off + 2u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; }

                float2 out[3];
                bfly3_f32(
                    sbuf[tg_pad_f32(sbase)],
                    c_mul(sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    inv,
                    out);

                sbuf[tg_pad_f32(dbase)] = out[0];
                sbuf[tg_pad_f32(dbase + mq)] = out[1];
                sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
            } else if (r == 4u) {
                uint tw_i = tw_off + 3u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }

                float2 out[4];
                bfly4_f32(
                    sbuf[tg_pad_f32(sbase)],
                    c_mul(sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    inv,
                    out);

                sbuf[tg_pad_f32(dbase)] = out[0];
                sbuf[tg_pad_f32(dbase + mq)] = out[1];
                sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
            } else if (r == 5u) {
                uint tw_i = tw_off + 4u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                float2 w4 = twiddles[tw_i + 3u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; w4.y = -w4.y; }

                float2 out[5];
                bfly5_f32(
                    sbuf[tg_pad_f32(sbase)],
                    c_mul(sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    c_mul(sbuf[tg_pad_f32(sbase + 4u * q)], w4),
                    inv,
                    out);

                sbuf[tg_pad_f32(dbase)] = out[0];
                sbuf[tg_pad_f32(dbase + mq)] = out[1];
                sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
                sbuf[tg_pad_f32(dbase + 4u * mq)] = out[4];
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
                    sbuf[tg_pad_f32(sbase)],
                    c_mul(sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    c_mul(sbuf[tg_pad_f32(sbase + 4u * q)], w4),
                    c_mul(sbuf[tg_pad_f32(sbase + 5u * q)], w5),
                    c_mul(sbuf[tg_pad_f32(sbase + 6u * q)], w6),
                    inv,
                    out);

                sbuf[tg_pad_f32(dbase)] = out[0];
                sbuf[tg_pad_f32(dbase + mq)] = out[1];
                sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
                sbuf[tg_pad_f32(dbase + 4u * mq)] = out[4];
                sbuf[tg_pad_f32(dbase + 5u * mq)] = out[5];
                sbuf[tg_pad_f32(dbase + 6u * mq)] = out[6];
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
                    sbuf[tg_pad_f32(sbase)],
                    c_mul(sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    c_mul(sbuf[tg_pad_f32(sbase + 4u * q)], w4),
                    c_mul(sbuf[tg_pad_f32(sbase + 5u * q)], w5),
                    c_mul(sbuf[tg_pad_f32(sbase + 6u * q)], w6),
                    c_mul(sbuf[tg_pad_f32(sbase + 7u * q)], w7),
                    inv,
                    out);

                sbuf[tg_pad_f32(dbase)] = out[0];
                sbuf[tg_pad_f32(dbase + mq)] = out[1];
                sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
                sbuf[tg_pad_f32(dbase + 4u * mq)] = out[4];
                sbuf[tg_pad_f32(dbase + 5u * mq)] = out[5];
                sbuf[tg_pad_f32(dbase + 6u * mq)] = out[6];
                sbuf[tg_pad_f32(dbase + 7u * mq)] = out[7];
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    float s = p.scale_hi;
    for (uint i = tid; i < n; i += tg_size) {
        data[base + i] = sbuf[tg_pad_f32(src_off + i)] * s;
    }
}

// Single-pass mixed-radix 7-smooth threadgroup-SRAM double-single FFT (N <= 512, up to 8 stages).
// Uses padded SRAM indexing (`tg_pad_ds`) to eliminate bank conflicts across all radix strides.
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
        sbuf[tg_pad_ds(i)] = data[base + i];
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
                bfly2_ds(sbuf[tg_pad_ds(sbase)], cds_mul(sbuf[tg_pad_ds(sbase + q)], w1), out);

                sbuf[tg_pad_ds(dbase)] = out[0];
                sbuf[tg_pad_ds(dbase + mq)] = out[1];
            } else if (r == 3u) {
                uint tw_i = tw_off + 2u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); }

                float4 out[3];
                bfly3_ds(
                    sbuf[tg_pad_ds(sbase)],
                    cds_mul(sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    inv,
                    out);

                sbuf[tg_pad_ds(dbase)] = out[0];
                sbuf[tg_pad_ds(dbase + mq)] = out[1];
                sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
            } else if (r == 4u) {
                uint tw_i = tw_off + 3u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3); }

                float4 out[4];
                bfly4_ds(
                    sbuf[tg_pad_ds(sbase)],
                    cds_mul(sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    inv,
                    out);

                sbuf[tg_pad_ds(dbase)] = out[0];
                sbuf[tg_pad_ds(dbase + mq)] = out[1];
                sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
            } else if (r == 5u) {
                uint tw_i = tw_off + 4u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                float4 w4 = twiddles[tw_i + 3u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3); w4 = cds_conj(w4); }

                float4 out[5];
                bfly5_ds(
                    sbuf[tg_pad_ds(sbase)],
                    cds_mul(sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    cds_mul(sbuf[tg_pad_ds(sbase + 4u * q)], w4),
                    inv,
                    out);

                sbuf[tg_pad_ds(dbase)] = out[0];
                sbuf[tg_pad_ds(dbase + mq)] = out[1];
                sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
                sbuf[tg_pad_ds(dbase + 4u * mq)] = out[4];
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
                    sbuf[tg_pad_ds(sbase)],
                    cds_mul(sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    cds_mul(sbuf[tg_pad_ds(sbase + 4u * q)], w4),
                    cds_mul(sbuf[tg_pad_ds(sbase + 5u * q)], w5),
                    cds_mul(sbuf[tg_pad_ds(sbase + 6u * q)], w6),
                    inv,
                    out);

                sbuf[tg_pad_ds(dbase)] = out[0];
                sbuf[tg_pad_ds(dbase + mq)] = out[1];
                sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
                sbuf[tg_pad_ds(dbase + 4u * mq)] = out[4];
                sbuf[tg_pad_ds(dbase + 5u * mq)] = out[5];
                sbuf[tg_pad_ds(dbase + 6u * mq)] = out[6];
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
                    sbuf[tg_pad_ds(sbase)],
                    cds_mul(sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    cds_mul(sbuf[tg_pad_ds(sbase + 4u * q)], w4),
                    cds_mul(sbuf[tg_pad_ds(sbase + 5u * q)], w5),
                    cds_mul(sbuf[tg_pad_ds(sbase + 6u * q)], w6),
                    cds_mul(sbuf[tg_pad_ds(sbase + 7u * q)], w7),
                    inv,
                    out);

                sbuf[tg_pad_ds(dbase)] = out[0];
                sbuf[tg_pad_ds(dbase + mq)] = out[1];
                sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
                sbuf[tg_pad_ds(dbase + 4u * mq)] = out[4];
                sbuf[tg_pad_ds(dbase + 5u * mq)] = out[5];
                sbuf[tg_pad_ds(dbase + 6u * mq)] = out[6];
                sbuf[tg_pad_ds(dbase + 7u * mq)] = out[7];
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    float2 s = float2(p.scale_hi, p.scale_lo);
    for (uint i = tid; i < n; i += tg_size) {
        data[base + i] = cds_scale(sbuf[tg_pad_ds(src_off + i)], s);
    }
}

// Multi-FFT-per-threadgroup batched radix-2 SRAM FP32 FFT (`2 <= N <= 64`, 128 threads/TG).
kernel void fft_tg_radix2_batched_f32(
    device float2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgRadix2BatchedParams& p [[buffer(2)]],
    threadgroup float2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint half_n = n >> 1;
    uint local_fft = tid >> (p.log2_n - 1u);
    uint local_tid = tid & (half_n - 1u);
    uint fft_idx = bid * p.ffts_per_tg + local_fft;
    bool active = (fft_idx < p.batch);
    uint base = fft_idx * n;
    uint shift = 32u - p.log2_n;
    threadgroup float2* my_sdata = sdata + local_fft * n;

    if (active) {
        uint idx0 = local_tid;
        uint idx1 = local_tid + half_n;
        my_sdata[tg_swizzle_r2_f32(metal::reverse_bits(idx0) >> shift)] = data[base + idx0];
        my_sdata[tg_swizzle_r2_f32(metal::reverse_bits(idx1) >> shift)] = data[base + idx1];
    }

    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint stage = 0u; stage < p.log2_n; ++stage) {
        if (active) {
            uint half_len = 1u << stage;
            uint step = half_len << 1;
            uint group = local_tid >> stage;
            uint j = local_tid & (half_len - 1u);
            uint i0 = group * step + j;
            uint i1 = i0 + half_len;

            float2 w = twiddles[half_len + j];
            if (p.inverse != 0u) {
                w.y = -w.y;
            }

            uint p0 = tg_swizzle_r2_f32(i0);
            uint p1 = tg_swizzle_r2_f32(i1);
            float2 u = my_sdata[p0];
            float2 v = c_mul(my_sdata[p1], w);

            my_sdata[p0] = u + v;
            my_sdata[p1] = u - v;
        }

        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (active) {
        float s = p.scale_hi;
        uint idx0 = local_tid;
        uint idx1 = local_tid + half_n;
        data[base + idx0] = my_sdata[tg_swizzle_r2_f32(idx0)] * s;
        data[base + idx1] = my_sdata[tg_swizzle_r2_f32(idx1)] * s;
    }
}

// Multi-FFT-per-threadgroup batched radix-2 SRAM double-single FFT (`2 <= N <= 64`, 128 threads/TG).
kernel void fft_tg_radix2_batched_ds(
    device float4* data [[buffer(0)]],
    device const float4* twiddles [[buffer(1)]],
    constant TgRadix2BatchedParams& p [[buffer(2)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint half_n = n >> 1;
    uint local_fft = tid >> (p.log2_n - 1u);
    uint local_tid = tid & (half_n - 1u);
    uint fft_idx = bid * p.ffts_per_tg + local_fft;
    bool active = (fft_idx < p.batch);
    uint base = fft_idx * n;
    uint shift = 32u - p.log2_n;
    threadgroup float4* my_sdata = sdata + local_fft * n;

    if (active) {
        uint idx0 = local_tid;
        uint idx1 = local_tid + half_n;
        my_sdata[tg_swizzle_r2_ds(metal::reverse_bits(idx0) >> shift)] = data[base + idx0];
        my_sdata[tg_swizzle_r2_ds(metal::reverse_bits(idx1) >> shift)] = data[base + idx1];
    }

    simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint stage = 0u; stage < p.log2_n; ++stage) {
        if (active) {
            uint half_len = 1u << stage;
            uint step = half_len << 1;
            uint group = local_tid >> stage;
            uint j = local_tid & (half_len - 1u);
            uint i0 = group * step + j;
            uint i1 = i0 + half_len;

            float4 w = twiddles[half_len + j];
            if (p.inverse != 0u) {
                w = cds_conj(w);
            }

            uint p0 = tg_swizzle_r2_ds(i0);
            uint p1 = tg_swizzle_r2_ds(i1);
            float4 u = my_sdata[p0];
            float4 v = cds_mul(my_sdata[p1], w);

            my_sdata[p0] = cds_add(u, v);
            my_sdata[p1] = cds_sub(u, v);
        }

        simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (active) {
        float2 s = float2(p.scale_hi, p.scale_lo);
        uint idx0 = local_tid;
        uint idx1 = local_tid + half_n;
        data[base + idx0] = cds_scale(my_sdata[tg_swizzle_r2_ds(idx0)], s);
        data[base + idx1] = cds_scale(my_sdata[tg_swizzle_r2_ds(idx1)], s);
    }
}

// Multi-FFT-per-threadgroup batched mixed-radix 7-smooth SRAM FP32 FFT (`3 <= N <= 64`, `>= 128` threads/TG).
kernel void fft_tg_mixed_batched_f32(
    device float2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgMixedParams& p [[buffer(2)]],
    threadgroup float2* sbuf [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint local_fft = tid / n;
    uint local_tid = tid - local_fft * n;
    uint fft_idx = bid * p.ffts_per_tg + local_fft;
    bool active = (fft_idx < p.batch);
    uint base = fft_idx * n;
    bool inv = (p.inverse != 0u);
    threadgroup float2* my_sbuf = sbuf + local_fft * p.sram_stride;

    if (active) {
        my_sbuf[tg_pad_f32(local_tid)] = data[base + local_tid];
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

        if (active && local_tid < bf) {
            uint idx = local_tid;
            uint j = idx / q;
            uint lane = idx - j * q;
            uint sbase = src_off + j * (r * q) + lane;
            uint dbase = dst_off + j * q + lane;

            if (r == 2u) {
                float2 w1 = twiddles[tw_off + j];
                if (inv) { w1.y = -w1.y; }

                float2 out[2];
                bfly2_f32(my_sbuf[tg_pad_f32(sbase)], c_mul(my_sbuf[tg_pad_f32(sbase + q)], w1), out);

                my_sbuf[tg_pad_f32(dbase)] = out[0];
                my_sbuf[tg_pad_f32(dbase + mq)] = out[1];
            } else if (r == 3u) {
                uint tw_i = tw_off + 2u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; }

                float2 out[3];
                bfly3_f32(
                    my_sbuf[tg_pad_f32(sbase)],
                    c_mul(my_sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    inv,
                    out);

                my_sbuf[tg_pad_f32(dbase)] = out[0];
                my_sbuf[tg_pad_f32(dbase + mq)] = out[1];
                my_sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
            } else if (r == 4u) {
                uint tw_i = tw_off + 3u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }

                float2 out[4];
                bfly4_f32(
                    my_sbuf[tg_pad_f32(sbase)],
                    c_mul(my_sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    inv,
                    out);

                my_sbuf[tg_pad_f32(dbase)] = out[0];
                my_sbuf[tg_pad_f32(dbase + mq)] = out[1];
                my_sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
            } else if (r == 5u) {
                uint tw_i = tw_off + 4u * j;
                float2 w1 = twiddles[tw_i];
                float2 w2 = twiddles[tw_i + 1u];
                float2 w3 = twiddles[tw_i + 2u];
                float2 w4 = twiddles[tw_i + 3u];
                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; w4.y = -w4.y; }

                float2 out[5];
                bfly5_f32(
                    my_sbuf[tg_pad_f32(sbase)],
                    c_mul(my_sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 4u * q)], w4),
                    inv,
                    out);

                my_sbuf[tg_pad_f32(dbase)] = out[0];
                my_sbuf[tg_pad_f32(dbase + mq)] = out[1];
                my_sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
                my_sbuf[tg_pad_f32(dbase + 4u * mq)] = out[4];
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
                    my_sbuf[tg_pad_f32(sbase)],
                    c_mul(my_sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 4u * q)], w4),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 5u * q)], w5),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 6u * q)], w6),
                    inv,
                    out);

                my_sbuf[tg_pad_f32(dbase)] = out[0];
                my_sbuf[tg_pad_f32(dbase + mq)] = out[1];
                my_sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
                my_sbuf[tg_pad_f32(dbase + 4u * mq)] = out[4];
                my_sbuf[tg_pad_f32(dbase + 5u * mq)] = out[5];
                my_sbuf[tg_pad_f32(dbase + 6u * mq)] = out[6];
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
                    my_sbuf[tg_pad_f32(sbase)],
                    c_mul(my_sbuf[tg_pad_f32(sbase + q)], w1),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 2u * q)], w2),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 3u * q)], w3),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 4u * q)], w4),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 5u * q)], w5),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 6u * q)], w6),
                    c_mul(my_sbuf[tg_pad_f32(sbase + 7u * q)], w7),
                    inv,
                    out);

                my_sbuf[tg_pad_f32(dbase)] = out[0];
                my_sbuf[tg_pad_f32(dbase + mq)] = out[1];
                my_sbuf[tg_pad_f32(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_f32(dbase + 3u * mq)] = out[3];
                my_sbuf[tg_pad_f32(dbase + 4u * mq)] = out[4];
                my_sbuf[tg_pad_f32(dbase + 5u * mq)] = out[5];
                my_sbuf[tg_pad_f32(dbase + 6u * mq)] = out[6];
                my_sbuf[tg_pad_f32(dbase + 7u * mq)] = out[7];
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    if (active) {
        float s = p.scale_hi;
        data[base + local_tid] = my_sbuf[tg_pad_f32(src_off + local_tid)] * s;
    }
}

// Multi-FFT-per-threadgroup batched mixed-radix 7-smooth SRAM double-single FFT (`3 <= N <= 64`, `>= 128` threads/TG).
kernel void fft_tg_mixed_batched_ds(
    device float4* data [[buffer(0)]],
    device const float4* twiddles [[buffer(1)]],
    constant TgMixedParams& p [[buffer(2)]],
    threadgroup float4* sbuf [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint local_fft = tid / n;
    uint local_tid = tid - local_fft * n;
    uint fft_idx = bid * p.ffts_per_tg + local_fft;
    bool active = (fft_idx < p.batch);
    uint base = fft_idx * n;
    bool inv = (p.inverse != 0u);
    threadgroup float4* my_sbuf = sbuf + local_fft * p.sram_stride;

    if (active) {
        my_sbuf[tg_pad_ds(local_tid)] = data[base + local_tid];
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

        if (active && local_tid < bf) {
            uint idx = local_tid;
            uint j = idx / q;
            uint lane = idx - j * q;
            uint sbase = src_off + j * (r * q) + lane;
            uint dbase = dst_off + j * q + lane;

            if (r == 2u) {
                float4 w1 = twiddles[tw_off + j];
                if (inv) { w1 = cds_conj(w1); }

                float4 out[2];
                bfly2_ds(my_sbuf[tg_pad_ds(sbase)], cds_mul(my_sbuf[tg_pad_ds(sbase + q)], w1), out);

                my_sbuf[tg_pad_ds(dbase)] = out[0];
                my_sbuf[tg_pad_ds(dbase + mq)] = out[1];
            } else if (r == 3u) {
                uint tw_i = tw_off + 2u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); }

                float4 out[3];
                bfly3_ds(
                    my_sbuf[tg_pad_ds(sbase)],
                    cds_mul(my_sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    inv,
                    out);

                my_sbuf[tg_pad_ds(dbase)] = out[0];
                my_sbuf[tg_pad_ds(dbase + mq)] = out[1];
                my_sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
            } else if (r == 4u) {
                uint tw_i = tw_off + 3u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3); }

                float4 out[4];
                bfly4_ds(
                    my_sbuf[tg_pad_ds(sbase)],
                    cds_mul(my_sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    inv,
                    out);

                my_sbuf[tg_pad_ds(dbase)] = out[0];
                my_sbuf[tg_pad_ds(dbase + mq)] = out[1];
                my_sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
            } else if (r == 5u) {
                uint tw_i = tw_off + 4u * j;
                float4 w1 = twiddles[tw_i];
                float4 w2 = twiddles[tw_i + 1u];
                float4 w3 = twiddles[tw_i + 2u];
                float4 w4 = twiddles[tw_i + 3u];
                if (inv) { w1 = cds_conj(w1); w2 = cds_conj(w2); w3 = cds_conj(w3); w4 = cds_conj(w4); }

                float4 out[5];
                bfly5_ds(
                    my_sbuf[tg_pad_ds(sbase)],
                    cds_mul(my_sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 4u * q)], w4),
                    inv,
                    out);

                my_sbuf[tg_pad_ds(dbase)] = out[0];
                my_sbuf[tg_pad_ds(dbase + mq)] = out[1];
                my_sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
                my_sbuf[tg_pad_ds(dbase + 4u * mq)] = out[4];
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
                    my_sbuf[tg_pad_ds(sbase)],
                    cds_mul(my_sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 4u * q)], w4),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 5u * q)], w5),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 6u * q)], w6),
                    inv,
                    out);

                my_sbuf[tg_pad_ds(dbase)] = out[0];
                my_sbuf[tg_pad_ds(dbase + mq)] = out[1];
                my_sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
                my_sbuf[tg_pad_ds(dbase + 4u * mq)] = out[4];
                my_sbuf[tg_pad_ds(dbase + 5u * mq)] = out[5];
                my_sbuf[tg_pad_ds(dbase + 6u * mq)] = out[6];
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
                    my_sbuf[tg_pad_ds(sbase)],
                    cds_mul(my_sbuf[tg_pad_ds(sbase + q)], w1),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 2u * q)], w2),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 3u * q)], w3),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 4u * q)], w4),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 5u * q)], w5),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 6u * q)], w6),
                    cds_mul(my_sbuf[tg_pad_ds(sbase + 7u * q)], w7),
                    inv,
                    out);

                my_sbuf[tg_pad_ds(dbase)] = out[0];
                my_sbuf[tg_pad_ds(dbase + mq)] = out[1];
                my_sbuf[tg_pad_ds(dbase + 2u * mq)] = out[2];
                my_sbuf[tg_pad_ds(dbase + 3u * mq)] = out[3];
                my_sbuf[tg_pad_ds(dbase + 4u * mq)] = out[4];
                my_sbuf[tg_pad_ds(dbase + 5u * mq)] = out[5];
                my_sbuf[tg_pad_ds(dbase + 6u * mq)] = out[6];
                my_sbuf[tg_pad_ds(dbase + 7u * mq)] = out[7];
            }
        }

        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint tmp = src_off;
        src_off = dst_off;
        dst_off = tmp;
    }

    if (active) {
        float2 s = float2(p.scale_hi, p.scale_lo);
        data[base + local_tid] = cds_scale(my_sbuf[tg_pad_ds(src_off + local_tid)], s);
    }
}
