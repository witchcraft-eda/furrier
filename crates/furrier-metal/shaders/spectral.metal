// ---- Batched GPU STFT Framing / Windowing & Welch PSD Accumulation Kernels ----

kernel void stft_frame_window_f32(
    device const float* signal [[buffer(0)]],
    device const float* window [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant StftFrameParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_frames * p.nfft;
    if (gid >= total) {
        return;
    }

    uint frame_total = gid / p.nfft;
    uint i = gid % p.nfft;

    if (i >= p.win_len) {
        dst[gid] = 0.0f;
        return;
    }

    uint b = frame_total / p.num_frames;
    uint f = frame_total % p.num_frames;
    uint p_idx = f * p.hop_len + i;

    if (p_idx >= p.pad_or_detrend && (p_idx - p.pad_or_detrend) < p.signal_len) {
        float s = signal[b * p.signal_len + (p_idx - p.pad_or_detrend)];
        dst[gid] = s * window[i];
    } else {
        dst[gid] = 0.0f;
    }
}

kernel void stft_frame_window_ds(
    device const float2* signal [[buffer(0)]],
    device const float2* window [[buffer(1)]],
    device float2* dst [[buffer(2)]],
    constant StftFrameParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_frames * p.nfft;
    if (gid >= total) {
        return;
    }

    uint frame_total = gid / p.nfft;
    uint i = gid % p.nfft;

    if (i >= p.win_len) {
        dst[gid] = float2(0.0f, 0.0f);
        return;
    }

    uint b = frame_total / p.num_frames;
    uint f = frame_total % p.num_frames;
    uint p_idx = f * p.hop_len + i;

    if (p_idx >= p.pad_or_detrend && (p_idx - p.pad_or_detrend) < p.signal_len) {
        float2 s = signal[b * p.signal_len + (p_idx - p.pad_or_detrend)];
        dst[gid] = ds_mul(s, window[i]);
    } else {
        dst[gid] = float2(0.0f, 0.0f);
    }
}

// One threadgroup (256 threads) per (batch, segment): SIMD-reduced constant detrend + window + zero-pad.
kernel void welch_frame_window_f32(
    device const float* signal [[buffer(0)]],
    device const float* window [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant StftFrameParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint num_simds [[simdgroups_per_threadgroup]])
{
    threadgroup float smem[32];

    uint total_segs = p.batch * p.num_frames;
    if (tgid >= total_segs) {
        return;
    }

    uint b = tgid / p.num_frames;
    uint s = tgid % p.num_frames;
    uint in_base = b * p.signal_len + s * p.hop_len;
    uint out_base = tgid * p.nfft;

    float mean = 0.0f;
    if (p.pad_or_detrend != 0u) {
        float acc = 0.0f;
        for (uint i = lid; i < p.win_len; i += 256u) {
            acc += signal[in_base + i];
        }

        float sg_sum = metal::simd_sum(acc);
        if (simd_lane == 0u) {
            smem[simd_gid] = sg_sum;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (simd_gid == 0u) {
            float partial = (simd_lane < num_simds) ? smem[simd_lane] : 0.0f;
            float total = metal::simd_sum(partial);
            if (simd_lane == 0u) {
                smem[0] = total;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        mean = smem[0] * p.inv_win_hi;
    }

    for (uint i = lid; i < p.nfft; i += 256u) {
        if (i < p.win_len) {
            dst[out_base + i] = (signal[in_base + i] - mean) * window[i];
        } else {
            dst[out_base + i] = 0.0f;
        }
    }
}

kernel void welch_frame_window_ds(
    device const float2* signal [[buffer(0)]],
    device const float2* window [[buffer(1)]],
    device float2* dst [[buffer(2)]],
    constant StftFrameParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
    threadgroup float2 smem[256];

    uint total_segs = p.batch * p.num_frames;
    if (tgid >= total_segs) {
        return;
    }

    uint b = tgid / p.num_frames;
    uint s = tgid % p.num_frames;
    uint in_base = b * p.signal_len + s * p.hop_len;
    uint out_base = tgid * p.nfft;

    float2 mean = float2(0.0f, 0.0f);
    if (p.pad_or_detrend != 0u) {
        float2 acc = float2(0.0f, 0.0f);
        for (uint i = lid; i < p.win_len; i += 256u) {
            acc = ds_add(acc, signal[in_base + i]);
        }
        smem[lid] = acc;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                smem[lid] = ds_add(smem[lid], smem[lid + stride]);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        mean = ds_mul(smem[0], float2(p.inv_win_hi, p.inv_win_lo));
    }

    for (uint i = lid; i < p.nfft; i += 256u) {
        if (i < p.win_len) {
            float2 centered = ds_sub(signal[in_base + i], mean);
            dst[out_base + i] = ds_mul(centered, window[i]);
        } else {
            dst[out_base + i] = float2(0.0f, 0.0f);
        }
    }
}

kernel void welch_power_accum_f32(
    device const float2* spec [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant WelchAccumParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.out_bins;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.out_bins;
    uint k = gid % p.out_bins;
    uint src_k = (k < p.spec_len) ? k : (p.nfft - k);
    uint batch_base = b * p.num_segments * p.spec_len + src_k;

    float acc = 0.0f;
    for (uint s = 0u; s < p.num_segments; ++s) {
        float2 z = spec[batch_base + s * p.spec_len];
        acc += metal::fma(z.x, z.x, z.y * z.y);
    }

    bool one_sided = (p.flags & 1u) != 0u;
    bool nfft_even = (p.flags & 2u) != 0u;
    if (one_sided && k > 0u && !(nfft_even && k == p.spec_len - 1u)) {
        acc *= 2.0f;
    }

    dst[gid] = acc * p.inv_scale_hi;
}

kernel void welch_power_accum_ds(
    device const float4* spec [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant WelchAccumParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.out_bins;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.out_bins;
    uint k = gid % p.out_bins;
    uint src_k = (k < p.spec_len) ? k : (p.nfft - k);
    uint batch_base = b * p.num_segments * p.spec_len + src_k;

    float2 acc = float2(0.0f, 0.0f);
    for (uint s = 0u; s < p.num_segments; ++s) {
        float4 z = spec[batch_base + s * p.spec_len];
        float2 pwr = ds_add(ds_mul(z.xy, z.xy), ds_mul(z.zw, z.zw));
        acc = ds_add(acc, pwr);
    }

    bool one_sided = (p.flags & 1u) != 0u;
    bool nfft_even = (p.flags & 2u) != 0u;
    if (one_sided && k > 0u && !(nfft_even && k == p.spec_len - 1u)) {
        acc = float2(2.0f * acc.x, 2.0f * acc.y);
    }

    dst[gid] = ds_mul(acc, float2(p.inv_scale_hi, p.inv_scale_lo));
}

// ---- GPU Chirp-Z Transform Real-Input Prep Kernels ----

kernel void czt_prep_real_f32(
    device const float* src [[buffer(0)]],
    device float2* padded [[buffer(1)]],
    device const float2* pre_chirp [[buffer(2)]],
    constant BluesteinParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.m;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.m;
    uint i = gid - b * p.m;

    if (i < p.n) {
        float x = src[b * p.n + i];
        padded[gid] = pre_chirp[i] * x;
    } else {
        padded[gid] = float2(0.0f, 0.0f);
    }
}

kernel void czt_prep_real_ds(
    device const float2* src [[buffer(0)]],
    device float4* padded [[buffer(1)]],
    device const float4* pre_chirp [[buffer(2)]],
    constant BluesteinParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.m;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.m;
    uint i = gid - b * p.m;

    if (i < p.n) {
        float2 x = src[b * p.n + i];
        padded[gid] = cds_scale(pre_chirp[i], x);
    } else {
        padded[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---- GPU Polyphase Filterbank DDC / DUC FIR Kernels ----

kernel void channelizer_analyze_fir_complex_f32(
    device const float2* src [[buffer(0)]],
    device const float* branches [[buffer(1)]],
    device float2* dst [[buffer(2)]],
    constant ChannelizerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_frames * p.num_channels;
    if (gid >= total) {
        return;
    }

    uint f = gid / p.num_channels;
    uint m = gid - f * p.num_channels;
    uint rev_m = p.num_channels - 1u - m;
    uint max_tap = metal::min(f + 1u, p.taps_per_channel);
    uint branch_base = m * p.taps_per_channel;

    float2 acc = float2(0.0f, 0.0f);

    for (uint tap = 0u; tap < max_tap; ++tap) {
        uint src_idx = (f - tap) * p.num_channels + rev_m;
        acc += src[src_idx] * branches[branch_base + tap];
    }

    dst[gid] = acc;
}

kernel void channelizer_analyze_fir_complex_ds(
    device const float4* src [[buffer(0)]],
    device const float2* branches [[buffer(1)]],
    device float4* dst [[buffer(2)]],
    constant ChannelizerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_frames * p.num_channels;
    if (gid >= total) {
        return;
    }

    uint f = gid / p.num_channels;
    uint m = gid - f * p.num_channels;
    uint rev_m = p.num_channels - 1u - m;
    uint max_tap = metal::min(f + 1u, p.taps_per_channel);
    uint branch_base = m * p.taps_per_channel;

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint tap = 0u; tap < max_tap; ++tap) {
        uint src_idx = (f - tap) * p.num_channels + rev_m;
        acc = cds_add(acc, cds_scale(src[src_idx], branches[branch_base + tap]));
    }

    dst[gid] = acc;
}

kernel void channelizer_analyze_fir_real_f32(
    device const float* src [[buffer(0)]],
    device const float* branches [[buffer(1)]],
    device float2* dst [[buffer(2)]],
    constant ChannelizerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_frames * p.num_channels;
    if (gid >= total) {
        return;
    }

    uint f = gid / p.num_channels;
    uint m = gid - f * p.num_channels;
    uint rev_m = p.num_channels - 1u - m;
    uint max_tap = metal::min(f + 1u, p.taps_per_channel);
    uint branch_base = m * p.taps_per_channel;

    float acc = 0.0f;

    for (uint tap = 0u; tap < max_tap; ++tap) {
        uint src_idx = (f - tap) * p.num_channels + rev_m;
        acc = metal::fma(src[src_idx], branches[branch_base + tap], acc);
    }

    dst[gid] = float2(acc, 0.0f);
}

kernel void channelizer_analyze_fir_real_ds(
    device const float2* src [[buffer(0)]],
    device const float2* branches [[buffer(1)]],
    device float4* dst [[buffer(2)]],
    constant ChannelizerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_frames * p.num_channels;
    if (gid >= total) {
        return;
    }

    uint f = gid / p.num_channels;
    uint m = gid - f * p.num_channels;
    uint rev_m = p.num_channels - 1u - m;
    uint max_tap = metal::min(f + 1u, p.taps_per_channel);
    uint branch_base = m * p.taps_per_channel;

    float2 acc = float2(0.0f, 0.0f);

    for (uint tap = 0u; tap < max_tap; ++tap) {
        uint src_idx = (f - tap) * p.num_channels + rev_m;
        acc = fft_ds_add(acc, fft_ds_mul(src[src_idx], branches[branch_base + tap]));
    }

    dst[gid] = float4(acc.x, acc.y, 0.0f, 0.0f);
}

kernel void channelizer_synthesize_fir_complex_f32(
    device const float2* src [[buffer(0)]],
    device const float* branches [[buffer(1)]],
    device float2* dst [[buffer(2)]],
    constant ChannelizerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_frames * p.num_channels;
    if (gid >= total) {
        return;
    }

    uint f = gid / p.num_channels;
    uint m = gid - f * p.num_channels;
    uint max_tap = metal::min(f + 1u, p.taps_per_channel);
    uint branch_base = m * p.taps_per_channel;

    float2 acc = float2(0.0f, 0.0f);

    for (uint tap = 0u; tap < max_tap; ++tap) {
        uint src_idx = (f - tap) * p.num_channels + m;
        acc += src[src_idx] * branches[branch_base + tap];
    }

    dst[gid] = acc;
}

kernel void channelizer_synthesize_fir_complex_ds(
    device const float4* src [[buffer(0)]],
    device const float2* branches [[buffer(1)]],
    device float4* dst [[buffer(2)]],
    constant ChannelizerParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.num_frames * p.num_channels;
    if (gid >= total) {
        return;
    }

    uint f = gid / p.num_channels;
    uint m = gid - f * p.num_channels;
    uint max_tap = metal::min(f + 1u, p.taps_per_channel);
    uint branch_base = m * p.taps_per_channel;

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint tap = 0u; tap < max_tap; ++tap) {
        uint src_idx = (f - tap) * p.num_channels + m;
        acc = cds_add(acc, cds_scale(src[src_idx], branches[branch_base + tap]));
    }

    dst[gid] = acc;
}
