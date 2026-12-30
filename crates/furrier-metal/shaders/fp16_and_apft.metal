// ---- Apple Silicon FP16 (`half2`) 32 KiB Threadgroup-SRAM FFT & Fused RFFT/IRFFT ----
//
// `half2` occupies 4 bytes (= 1 bank of Apple Silicon's 32-bank threadgroup SRAM), enabling
// single-pass SRAM FFT up to `N = 8192` complex (`32 KiB`) and single-pass fused RFFT/IRFFT up
// to `N = 16384` real (`half_n = 8192` complex `half2` = `32 KiB`). Butterflies accumulate in
// FP32 registers (`float2`) with FP32 twiddles and store back to `half2` SRAM/device memory,
// doubling memory bandwidth and SRAM capacity while avoiding intermediate FP16 overflow.

// Zero-overhead GF(2) bijection on 0..2^k achieving literal 0 bank conflicts across every
// radix-2/4/8 stage and operand for N = 2..8192 on Apple Silicon 32-bank threadgroup SRAM.
inline uint tg_swizzle_f16(uint i) {
    uint hi = i >> 5;
    return i ^ ((hi ^ (hi << 1) ^ (hi << 3) ^ (hi >> 5)) & 0x1Fu);
}

inline void tg_high_radix_stages_f16(
    threadgroup half2* sdata,
    device const float2* twiddles,
    constant TgHighRadixParams& p,
    uint tid,
    uint tg_size,
    bool write_global,
    device half2* global_out,
    uint global_base)
{
    uint n = p.n;
    bool inv = (p.inverse != 0u);
    float scale = p.scale_hi;
    uint m_log2 = 0u;

    for (uint st = 0u; st < p.num_stages; ++st) {
        uint r = p.radices[st];
        uint r_log2 = (r == 8u) ? 3u : ((r == 4u) ? 2u : 1u);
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

                float2 x0 = float2(sdata[tg_swizzle_f16(g)]);
                float2 x1 = float2(sdata[tg_swizzle_f16(g + m)]);

                if (j != 0u) {
                    float2 w1 = twiddles[j * tw_step];
                    if (inv) {
                        w1.y = -w1.y;
                    }
                    x1 = c_mul(x1, w1);
                }

                float2 y0 = x0 + x1;
                float2 y1 = x0 - x1;

                if (is_last && write_global) {
                    global_out[global_base + g] = half2(y0 * scale);
                    global_out[global_base + g + m] = half2(y1 * scale);
                } else {
                    sdata[tg_swizzle_f16(g)] = half2(y0);
                    sdata[tg_swizzle_f16(g + m)] = half2(y1);
                }
            }
        } else if (r == 4u) {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = float2(sdata[tg_swizzle_f16(g)]);
                float2 x1 = float2(sdata[tg_swizzle_f16(g + (m << 1))]);
                float2 x2 = float2(sdata[tg_swizzle_f16(g + m)]);
                float2 x3 = float2(sdata[tg_swizzle_f16(g + 3u * m)]);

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
                    global_out[global_base + g] = half2(out[0] * scale);
                    global_out[global_base + g + m] = half2(out[1] * scale);
                    global_out[global_base + g + (m << 1)] = half2(out[2] * scale);
                    global_out[global_base + g + 3u * m] = half2(out[3] * scale);
                } else {
                    sdata[tg_swizzle_f16(g)] = half2(out[0]);
                    sdata[tg_swizzle_f16(g + m)] = half2(out[1]);
                    sdata[tg_swizzle_f16(g + (m << 1))] = half2(out[2]);
                    sdata[tg_swizzle_f16(g + 3u * m)] = half2(out[3]);
                }
            }
        } else {
            for (uint idx = tid; idx < bf_count; idx += tg_size) {
                uint group = idx >> m_log2;
                uint j = idx & m_mask;
                uint g = (group << rm_log2) + j;

                float2 x0 = float2(sdata[tg_swizzle_f16(g)]);
                float2 x1 = float2(sdata[tg_swizzle_f16(g + (m << 2))]);
                float2 x2 = float2(sdata[tg_swizzle_f16(g + (m << 1))]);
                float2 x3 = float2(sdata[tg_swizzle_f16(g + 6u * m)]);
                float2 x4 = float2(sdata[tg_swizzle_f16(g + m)]);
                float2 x5 = float2(sdata[tg_swizzle_f16(g + 5u * m)]);
                float2 x6 = float2(sdata[tg_swizzle_f16(g + 3u * m)]);
                float2 x7 = float2(sdata[tg_swizzle_f16(g + 7u * m)]);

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
                    global_out[global_base + g] = half2(out[0] * scale);
                    global_out[global_base + g + m] = half2(out[1] * scale);
                    global_out[global_base + g + (m << 1)] = half2(out[2] * scale);
                    global_out[global_base + g + 3u * m] = half2(out[3] * scale);
                    global_out[global_base + g + (m << 2)] = half2(out[4] * scale);
                    global_out[global_base + g + 5u * m] = half2(out[5] * scale);
                    global_out[global_base + g + 6u * m] = half2(out[6] * scale);
                    global_out[global_base + g + 7u * m] = half2(out[7] * scale);
                } else {
                    sdata[tg_swizzle_f16(g)] = half2(out[0]);
                    sdata[tg_swizzle_f16(g + m)] = half2(out[1]);
                    sdata[tg_swizzle_f16(g + (m << 1))] = half2(out[2]);
                    sdata[tg_swizzle_f16(g + 3u * m)] = half2(out[3]);
                    sdata[tg_swizzle_f16(g + (m << 2))] = half2(out[4]);
                    sdata[tg_swizzle_f16(g + 5u * m)] = half2(out[5]);
                    sdata[tg_swizzle_f16(g + 6u * m)] = half2(out[6]);
                    sdata[tg_swizzle_f16(g + 7u * m)] = half2(out[7]);
                }
            }
        }

        if (!is_last || !write_global) {
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        m_log2 = rm_log2;
    }
}

// Single-pass FP16 threadgroup-SRAM radix-2/4/8 FFT (power-of-two 2 <= N <= 8192).
kernel void fft_tg_high_radix_f16(
    device half2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant TgHighRadixParams& p [[buffer(2)]],
    threadgroup half2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint n = p.n;
    uint base = bid * n;
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < n; idx += tg_size) {
        sdata[tg_swizzle_f16(metal::reverse_bits(idx) >> shift)] = data[base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_f16(sdata, twiddles, p, tid, tg_size, true, data, base);
}

// Fused single-pass FP16 threadgroup-SRAM RFFT (power-of-two 4 <= N <= 16384, half_n <= 8192).
kernel void rfft_tg_even_f16(
    device const half2* real_in [[buffer(0)]],
    device half2* spec [[buffer(1)]],
    device const float2* fft_twiddles [[buffer(2)]],
    device const float2* half_twiddles [[buffer(3)]],
    constant TgHighRadixParams& p [[buffer(4)]],
    threadgroup half2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint half_n = p.n;
    uint in_base = bid * half_n;
    uint spec_base = bid * (half_n + 1u);
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < half_n; idx += tg_size) {
        sdata[tg_swizzle_f16(metal::reverse_bits(idx) >> shift)] = real_in[in_base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_f16(sdata, fft_twiddles, p, tid, tg_size, false, spec, spec_base);

    for (uint k = tid; k <= half_n; k += tg_size) {
        if (k == 0u) {
            float2 z0 = float2(sdata[tg_swizzle_f16(0u)]);
            spec[spec_base] = half2(z0.x + z0.y, 0.0f);
        } else if (k == half_n) {
            float2 z0 = float2(sdata[tg_swizzle_f16(0u)]);
            spec[spec_base + half_n] = half2(z0.x - z0.y, 0.0f);
        } else {
            float2 a = float2(sdata[tg_swizzle_f16(k)]);
            float2 bval = c_conj(float2(sdata[tg_swizzle_f16(half_n - k)]));
            float2 even_part = 0.5f * (a + bval);
            float2 odd_part = float2(0.5f * (a.y - bval.y), 0.5f * (bval.x - a.x));
            spec[spec_base + k] = half2(even_part + c_mul(odd_part, half_twiddles[k]));
        }
    }
}

// Fused single-pass FP16 threadgroup-SRAM IRFFT (power-of-two 4 <= N <= 16384, half_n <= 8192).
kernel void irfft_tg_even_f16(
    device const half2* spec [[buffer(0)]],
    device half2* real_out [[buffer(1)]],
    device const float2* fft_twiddles [[buffer(2)]],
    device const float2* half_twiddles [[buffer(3)]],
    constant TgHighRadixParams& p [[buffer(4)]],
    threadgroup half2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint half_n = p.n;
    uint spec_base = bid * (half_n + 1u);
    uint out_base = bid * half_n;
    uint shift = 32u - p.log2_n;

    for (uint k = tid; k < half_n; k += tg_size) {
        float2 packed;
        if (k == 0u) {
            float dc = float(spec[spec_base].x);
            float nyq = float(spec[spec_base + half_n].x);
            packed = float2(dc + nyq, dc - nyq);
        } else {
            float2 a = float2(spec[spec_base + k]);
            float2 bval = c_conj(float2(spec[spec_base + (half_n - k)]));
            float2 sum = a + bval;
            float2 diff = a - bval;
            float2 rot = c_mul(diff, c_conj(half_twiddles[k]));
            packed = float2(sum.x - rot.y, sum.y + rot.x);
        }

        sdata[tg_swizzle_f16(metal::reverse_bits(k) >> shift)] = half2(packed);
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_f16(sdata, fft_twiddles, p, tid, tg_size, true, real_out, out_base);
}

// Batched bank-conflict-free 16x16 tiled FP16 complex (`half2`) transpose (`rows x cols -> cols x rows`).
kernel void transpose_2d_f16(
    device const half2* src [[buffer(0)]],
    device half2* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    threadgroup half2 tile[16][17];

    uint b = gid.z;
    if (b >= p.batch) {
        return;
    }

    uint mat_off = b * p.rows * p.cols;
    uint c = gid.x * 16u + tid.x;
    uint r = gid.y * 16u + tid.y;

    if (r < p.rows && c < p.cols) {
        tile[tid.y][tid.x] = src[mat_off + r * p.cols + c];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint out_r = gid.x * 16u + tid.y;
    uint out_c = gid.y * 16u + tid.x;

    if (out_r < p.cols && out_c < p.rows) {
        dst[mat_off + out_r * p.rows + out_c] = tile[tid.x][tid.y];
    }
}

// Contiguous FP16 complex (`half2`) copy with FP32 fused scaling.
kernel void scale_copy_f16(
    device const half2* src [[buffer(0)]],
    device half2* dst [[buffer(1)]],
    constant ScaleCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = half2(float2(src[gid]) * p.scale_hi);
}

// ---- GPU Batched Almost-Periodic Fourier Transform (`MetalApftPlan`, FP32 & Double-Single) ----

// Batched APFT synthesis (`spec[batch, num_tones]` -> `samples[batch, num_samples]`), FP32.
// `inv_mat` is column-major `(num_real x num_samples)` (`col * num_samples + row`) with columns
// `1..num_real` pre-scaled by `sqrt(2)` so adjacent `row` threads read at unit stride 1.
kernel void apft_freq_to_time_f32(
    device const float2* spec [[buffer(0)]],
    device float* samples [[buffer(1)]],
    device const float* inv_mat [[buffer(2)]],
    constant ApftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_samples;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.num_samples;
    uint row = gid - b * p.num_samples;
    uint sbase = b * p.num_tones;
    uint ns = p.num_samples;

    float acc = inv_mat[row] * spec[sbase].x;

    for (uint m = 1u; m < p.num_tones; ++m) {
        float2 cm = spec[sbase + m];
        acc = metal::fma(inv_mat[(2u * m - 1u) * ns + row], cm.x, acc);
        acc = metal::fma(inv_mat[(2u * m) * ns + row], cm.y, acc);
    }

    samples[gid] = acc;
}

// Batched APFT analysis (`samples[batch, num_samples]` -> `spec[batch, num_tones]`), FP32.
// `fwd_mat` is stored as two coalesced `(num_samples x num_tones)` planes: `fwd_re[n * num_tones + m]`
// followed by `fwd_im[n * num_tones + m]` (with `m >= 1` pre-scaled by `1/sqrt(2)`), so adjacent
// `m` threads read at unit stride 1 while `samples[xbase + n]` broadcasts across the SIMDgroup.
kernel void apft_time_to_freq_f32(
    device const float* samples [[buffer(0)]],
    device float2* spec [[buffer(1)]],
    device const float* fwd_mat [[buffer(2)]],
    constant ApftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_tones;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.num_tones;
    uint m = gid - b * p.num_tones;
    uint xbase = b * p.num_samples;
    uint nt = p.num_tones;
    uint plane = p.num_samples * nt;

    if (m == 0u) {
        float acc = 0.0f;
        for (uint n = 0u; n < p.num_samples; ++n) {
            acc = metal::fma(fwd_mat[n * nt], samples[xbase + n], acc);
        }
        spec[gid] = float2(acc, 0.0f);
        return;
    }

    float acc_re = 0.0f;
    float acc_im = 0.0f;

    for (uint n = 0u; n < p.num_samples; ++n) {
        float xn = samples[xbase + n];
        uint idx = n * nt + m;
        acc_re = metal::fma(fwd_mat[idx], xn, acc_re);
        acc_im = metal::fma(fwd_mat[plane + idx], xn, acc_im);
    }

    spec[gid] = float2(acc_re, acc_im);
}

// Batched APFT synthesis (`spec[batch, num_tones]` -> `samples[batch, num_samples]`), ~48-bit DS.
// Coalesced column-major `inv_mat` (`col * num_samples + row`).
kernel void apft_freq_to_time_ds(
    device const float4* spec [[buffer(0)]],
    device float2* samples [[buffer(1)]],
    device const float2* inv_mat [[buffer(2)]],
    constant ApftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_samples;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.num_samples;
    uint row = gid - b * p.num_samples;
    uint sbase = b * p.num_tones;
    uint ns = p.num_samples;

    float2 acc = ds_mul(inv_mat[row], spec[sbase].xy);

    for (uint m = 1u; m < p.num_tones; ++m) {
        float4 cm = spec[sbase + m];
        acc = ds_add(acc, ds_mul(inv_mat[(2u * m - 1u) * ns + row], cm.xy));
        acc = ds_add(acc, ds_mul(inv_mat[(2u * m) * ns + row], cm.zw));
    }

    samples[gid] = acc;
}

// Batched APFT analysis (`samples[batch, num_samples]` -> `spec[batch, num_tones]`), ~48-bit DS.
// Coalesced split-plane `fwd_mat` (`fwd_re[n * num_tones + m]`, `fwd_im[n * num_tones + m]`).
kernel void apft_time_to_freq_ds(
    device const float2* samples [[buffer(0)]],
    device float4* spec [[buffer(1)]],
    device const float2* fwd_mat [[buffer(2)]],
    constant ApftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_tones;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.num_tones;
    uint m = gid - b * p.num_tones;
    uint xbase = b * p.num_samples;
    uint nt = p.num_tones;
    uint plane = p.num_samples * nt;

    if (m == 0u) {
        float2 acc = float2(0.0f, 0.0f);
        for (uint n = 0u; n < p.num_samples; ++n) {
            acc = ds_add(acc, ds_mul(fwd_mat[n * nt], samples[xbase + n]));
        }
        spec[gid] = float4(acc.x, acc.y, 0.0f, 0.0f);
        return;
    }

    float2 acc_re = float2(0.0f, 0.0f);
    float2 acc_im = float2(0.0f, 0.0f);

    for (uint n = 0u; n < p.num_samples; ++n) {
        float2 xn = samples[xbase + n];
        uint idx = n * nt + m;
        acc_re = ds_add(acc_re, ds_mul(fwd_mat[idx], xn));
        acc_im = ds_add(acc_im, ds_mul(fwd_mat[plane + idx], xn));
    }

    spec[gid] = float4(acc_re.x, acc_re.y, acc_im.x, acc_im.y);
}
