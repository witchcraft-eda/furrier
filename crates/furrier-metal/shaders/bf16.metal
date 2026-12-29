// ---- Apple Silicon BF16 (IEEE-754 bfloat16 `ushort2`) Storage + FP32 Compute FFT Kernels ----
//
// `ushort2` occupies 4 bytes (= 1 bank of Apple Silicon's 32-bank threadgroup SRAM), enabling
// single-pass SRAM FFT up to `N = 8192` complex (`32 KiB`) with exact IEEE-754 round-to-nearest-
// even `bfloat16 <-> f32` conversion and full `FP32` register butterflies. Preserves the full
// `f32` dynamic range (`~1e±38`) without `FP16`'s `65504` overflow ceiling.

inline float bf16_bits_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float2 bf16x2_to_f32x2(ushort2 v) {
    return float2(bf16_bits_to_f32(v.x), bf16_bits_to_f32(v.y));
}

inline ushort f32_to_bf16_rne(float val) {
    uint bits = as_type<uint>(val);
    uint abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits > 0x7F800000u) {
        return ushort((bits >> 16) | 0x0040u);
    }

    if (abs_bits == 0x7F800000u) {
        return ushort(bits >> 16);
    }

    uint lsb = (bits >> 16) & 1u;
    return ushort((bits + (0x7FFFu + lsb)) >> 16);
}

inline ushort2 f32x2_to_bf16x2(float2 v) {
    return ushort2(f32_to_bf16_rne(v.x), f32_to_bf16_rne(v.y));
}

// Zero-overhead GF(2) bijection on 0..2^k achieving 0 bank conflicts on 4-byte SRAM elements
// across radix-2/4/8/16 stages for N = 2..8192 on Apple Silicon 32-bank threadgroup SRAM.
inline uint tg_swizzle_bf16(uint i) {
    uint hi = i >> 5;
    return i ^ ((hi ^ (hi << 1) ^ (hi << 3) ^ (hi >> 5)) & 0x1Fu);
}

inline void tg_high_radix_stages_bf16(
    threadgroup ushort2* sdata,
    device const float2* twiddles,
    constant TgHighRadixParams& p,
    uint tid,
    uint tg_size,
    device ushort2* global_out,
    uint global_base)
{
    uint n = p.n;
    bool inv = (p.inverse != 0u);
    float scale = p.scale_hi;
    uint m_log2 = 0u;

    for (uint st = 0u; st < p.num_stages; ++st) {
        uint r = p.radices[st];
        uint r_log2 = (r == 16u) ? 4u : ((r == 8u) ? 3u : ((r == 4u) ? 2u : 1u));
        uint m = 1u << m_log2;
        uint m_mask = m - 1u;
        uint rm_log2 = m_log2 + r_log2;
        uint tw_step = n >> rm_log2;
        uint bf_count = n >> r_log2;
        bool is_last = (st + 1u == p.num_stages);

        if (r == 2u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g)]);
                float2 x1 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + m)]);

                if (j != 0u) {
                    float2 w1 = twiddles[j * tw_step];
                    if (inv) { w1.y = -w1.y; }
                    x1 = c_mul(x1, w1);
                }

                float2 y0 = x0 + x1;
                float2 y1 = x0 - x1;

                if (is_last) {
                    global_out[global_base + g] = f32x2_to_bf16x2(y0 * scale);
                    global_out[global_base + g + m] = f32x2_to_bf16x2(y1 * scale);
                } else {
                    sdata[tg_swizzle_bf16(g)] = f32x2_to_bf16x2(y0);
                    sdata[tg_swizzle_bf16(g + m)] = f32x2_to_bf16x2(y1);
                }
            }
        } else if (r == 4u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g)]);
                float2 x1 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + (m << 1))]);
                float2 x2 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + m)]);
                float2 x3 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 3u * m)]);

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    float2 w1 = twiddles[k1];
                    float2 w2 = twiddles[k1 << 1];
                    float2 w3 = twiddles[k1 * 3u];
                    if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }
                    x1 = c_mul(x1, w1);
                    x2 = c_mul(x2, w2);
                    x3 = c_mul(x3, w3);
                }

                float2 out[4];
                bfly4_f32(x0, x1, x2, x3, inv, out);

                if (is_last) {
                    global_out[global_base + g] = f32x2_to_bf16x2(out[0] * scale);
                    global_out[global_base + g + m] = f32x2_to_bf16x2(out[1] * scale);
                    global_out[global_base + g + (m << 1)] = f32x2_to_bf16x2(out[2] * scale);
                    global_out[global_base + g + 3u * m] = f32x2_to_bf16x2(out[3] * scale);
                } else {
                    sdata[tg_swizzle_bf16(g)] = f32x2_to_bf16x2(out[0]);
                    sdata[tg_swizzle_bf16(g + m)] = f32x2_to_bf16x2(out[1]);
                    sdata[tg_swizzle_bf16(g + (m << 1))] = f32x2_to_bf16x2(out[2]);
                    sdata[tg_swizzle_bf16(g + 3u * m)] = f32x2_to_bf16x2(out[3]);
                }
            }
        } else if (r == 8u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g)]);
                float2 x1 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + (m << 2))]);
                float2 x2 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + (m << 1))]);
                float2 x3 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 6u * m)]);
                float2 x4 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + m)]);
                float2 x5 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 5u * m)]);
                float2 x6 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 3u * m)]);
                float2 x7 = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 7u * m)]);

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

                if (is_last) {
                    global_out[global_base + g] = f32x2_to_bf16x2(out[0] * scale);
                    global_out[global_base + g + m] = f32x2_to_bf16x2(out[1] * scale);
                    global_out[global_base + g + (m << 1)] = f32x2_to_bf16x2(out[2] * scale);
                    global_out[global_base + g + 3u * m] = f32x2_to_bf16x2(out[3] * scale);
                    global_out[global_base + g + (m << 2)] = f32x2_to_bf16x2(out[4] * scale);
                    global_out[global_base + g + 5u * m] = f32x2_to_bf16x2(out[5] * scale);
                    global_out[global_base + g + 6u * m] = f32x2_to_bf16x2(out[6] * scale);
                    global_out[global_base + g + 7u * m] = f32x2_to_bf16x2(out[7] * scale);
                } else {
                    sdata[tg_swizzle_bf16(g)] = f32x2_to_bf16x2(out[0]);
                    sdata[tg_swizzle_bf16(g + m)] = f32x2_to_bf16x2(out[1]);
                    sdata[tg_swizzle_bf16(g + (m << 1))] = f32x2_to_bf16x2(out[2]);
                    sdata[tg_swizzle_bf16(g + 3u * m)] = f32x2_to_bf16x2(out[3]);
                    sdata[tg_swizzle_bf16(g + (m << 2))] = f32x2_to_bf16x2(out[4]);
                    sdata[tg_swizzle_bf16(g + 5u * m)] = f32x2_to_bf16x2(out[5]);
                    sdata[tg_swizzle_bf16(g + 6u * m)] = f32x2_to_bf16x2(out[6]);
                    sdata[tg_swizzle_bf16(g + 7u * m)] = f32x2_to_bf16x2(out[7]);
                }
            }
        } else {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x[16];
                x[0] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g)]);
                x[1] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + (m << 3))]);
                x[2] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + (m << 2))]);
                x[3] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 12u * m)]);
                x[4] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + (m << 1))]);
                x[5] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 10u * m)]);
                x[6] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 6u * m)]);
                x[7] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 14u * m)]);
                x[8] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + m)]);
                x[9] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 9u * m)]);
                x[10] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 5u * m)]);
                x[11] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 13u * m)]);
                x[12] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 3u * m)]);
                x[13] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 11u * m)]);
                x[14] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 7u * m)]);
                x[15] = bf16x2_to_f32x2(sdata[tg_swizzle_bf16(g + 15u * m)]);

                if (j != 0u) {
                    uint k1 = j * tw_step;
                    for (uint q = 1u; q < 16u; ++q) {
                        float2 wq = twiddles[k1 * q];
                        if (inv) { wq.y = -wq.y; }
                        x[q] = c_mul(x[q], wq);
                    }
                }

                float2 out[16];
                bfly16_f32(x, inv, out);

                if (is_last) {
                    for (uint q = 0u; q < 16u; ++q) {
                        global_out[global_base + g + q * m] = f32x2_to_bf16x2(out[q] * scale);
                    }
                } else {
                    for (uint q = 0u; q < 16u; ++q) {
                        sdata[tg_swizzle_bf16(g + q * m)] = f32x2_to_bf16x2(out[q]);
                    }
                }
            }
        }

        if (!is_last) {
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        m_log2 = rm_log2;
    }
}

// Single-pass BF16 threadgroup-SRAM radix-2/4/8/16 FFT (power-of-two 2 <= N <= 8192).
kernel void fft_tg_high_radix_bf16(
    device ushort2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgHighRadixParams& p [[buffer(2)]],
    threadgroup ushort2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint base = bid * n;
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < n; idx += tg_size) {
        sdata[tg_swizzle_bf16(metal::reverse_bits(idx) >> shift)] = data[base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_bf16(sdata, twiddles, p, tid, tg_size, data, base);
}

// Streaming BF16 complex -> FP32 complex conversion for arbitrary-length transforms.
kernel void bf16_to_f32_complex(
    device const ushort2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant Bf16ConvertParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = bf16x2_to_f32x2(src[gid]);
}

// Streaming FP32 complex -> BF16 complex round-to-nearest-even conversion.
kernel void f32_to_bf16_complex(
    device const float2* src [[buffer(0)]],
    device ushort2* dst [[buffer(1)]],
    constant Bf16ConvertParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = f32x2_to_bf16x2(src[gid]);
}
