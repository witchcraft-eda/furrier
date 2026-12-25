// ---- Real-to-complex (RFFT / IRFFT) packing & unpacking kernels (FP32 & Double-Single) ----

kernel void rfft_unpack_even_f32(
    device const float2* z [[buffer(0)]],
    device float2* spec [[buffer(1)]],
    device const float2* half_twiddles [[buffer(2)]],
    constant RfftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid - b * p.spec_len;
    uint zbase = b * p.half_n;

    if (k == 0u) {
        float2 z0 = z[zbase];
        spec[gid] = float2(z0.x + z0.y, 0.0f);
        return;
    }

    if (k == p.half_n) {
        float2 z0 = z[zbase];
        spec[gid] = float2(z0.x - z0.y, 0.0f);
        return;
    }

    float2 a = z[zbase + k];
    float2 bval = c_conj(z[zbase + (p.half_n - k)]);

    float2 even_part = 0.5f * (a + bval);
    float2 odd_part = float2(0.5f * (a.y - bval.y), 0.5f * (bval.x - a.x));

    spec[gid] = even_part + c_mul(odd_part, half_twiddles[k]);
}

kernel void irfft_pack_even_f32(
    device const float2* spec [[buffer(0)]],
    device float2* z [[buffer(1)]],
    device const float2* half_twiddles [[buffer(2)]],
    constant RfftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.half_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.half_n;
    uint k = gid - b * p.half_n;
    uint sbase = b * p.spec_len;

    if (k == 0u) {
        float dc = spec[sbase].x;
        float nyq = spec[sbase + p.half_n].x;
        z[gid] = float2(dc + nyq, dc - nyq);
        return;
    }

    float2 a = spec[sbase + k];
    float2 bval = c_conj(spec[sbase + (p.half_n - k)]);

    float2 sum = a + bval;
    float2 diff = a - bval;
    float2 w_inv = c_conj(half_twiddles[k]);
    float2 rot = c_mul(diff, w_inv);

    z[gid] = float2(sum.x - rot.y, sum.y + rot.x);
}

kernel void real_to_complex_f32(
    device const float* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    dst[gid] = float2(src[gid], 0.0f);
}

kernel void slice_spectrum_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid - b * p.spec_len;
    dst[gid] = src[b * p.n + k];
}

kernel void expand_hermitian_f32(
    device const float2* spec [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint k = gid - b * p.n;
    uint sbase = b * p.spec_len;

    if (k == 0u) {
        dst[gid] = float2(spec[sbase].x, 0.0f);
    } else if (k < p.spec_len) {
        dst[gid] = spec[sbase + k];
    } else {
        dst[gid] = c_conj(spec[sbase + (p.n - k)]);
    }
}

kernel void complex_to_real_f32(
    device const float2* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    dst[gid] = src[gid].x * p.scale;
}

kernel void rfft_unpack_even_ds(
    device const float4* z [[buffer(0)]],
    device float4* spec [[buffer(1)]],
    device const float4* half_twiddles [[buffer(2)]],
    constant RfftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid - b * p.spec_len;
    uint zbase = b * p.half_n;

    if (k == 0u) {
        float4 z0 = z[zbase];
        float2 re = ds_add(z0.xy, z0.zw);
        spec[gid] = float4(re.x, re.y, 0.0f, 0.0f);
        return;
    }

    if (k == p.half_n) {
        float4 z0 = z[zbase];
        float2 re = ds_sub(z0.xy, z0.zw);
        spec[gid] = float4(re.x, re.y, 0.0f, 0.0f);
        return;
    }

    float4 a = z[zbase + k];
    float4 bval = cds_conj(z[zbase + (p.half_n - k)]);

    const float2 half_s = float2(0.5f, 0.0f);
    float4 even_part = cds_scale(cds_add(a, bval), half_s);
    float2 odd_re = ds_mul(ds_sub(a.zw, bval.zw), half_s);
    float2 odd_im = ds_mul(ds_sub(bval.xy, a.xy), half_s);
    float4 odd_part = float4(odd_re.x, odd_re.y, odd_im.x, odd_im.y);

    spec[gid] = cds_add(even_part, cds_mul(odd_part, half_twiddles[k]));
}

kernel void irfft_pack_even_ds(
    device const float4* spec [[buffer(0)]],
    device float4* z [[buffer(1)]],
    device const float4* half_twiddles [[buffer(2)]],
    constant RfftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.half_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.half_n;
    uint k = gid - b * p.half_n;
    uint sbase = b * p.spec_len;

    if (k == 0u) {
        float2 dc = spec[sbase].xy;
        float2 nyq = spec[sbase + p.half_n].xy;
        float2 re = ds_add(dc, nyq);
        float2 im = ds_sub(dc, nyq);
        z[gid] = float4(re.x, re.y, im.x, im.y);
        return;
    }

    float4 a = spec[sbase + k];
    float4 bval = cds_conj(spec[sbase + (p.half_n - k)]);

    float4 sum = cds_add(a, bval);
    float4 diff = cds_sub(a, bval);
    float4 w_inv = cds_conj(half_twiddles[k]);
    float4 rot = cds_mul(diff, w_inv);

    float2 re = ds_sub(sum.xy, rot.zw);
    float2 im = ds_add(sum.zw, rot.xy);
    z[gid] = float4(re.x, re.y, im.x, im.y);
}

kernel void real_to_complex_ds(
    device const float2* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    float2 v = src[gid];
    dst[gid] = float4(v.x, v.y, 0.0f, 0.0f);
}

kernel void slice_spectrum_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid - b * p.spec_len;
    dst[gid] = src[b * p.n + k];
}

kernel void expand_hermitian_ds(
    device const float4* spec [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint k = gid - b * p.n;
    uint sbase = b * p.spec_len;

    if (k == 0u) {
        float4 s0 = spec[sbase];
        dst[gid] = float4(s0.x, s0.y, 0.0f, 0.0f);
    } else if (k < p.spec_len) {
        dst[gid] = spec[sbase + k];
    } else {
        dst[gid] = cds_conj(spec[sbase + (p.n - k)]);
    }
}

kernel void complex_to_real_ds(
    device const float4* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant RfftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    dst[gid] = ds_mul(src[gid].xy, float2(p.scale, p.scale_lo));
}

// ---- Fused single-pass threadgroup-SRAM RFFT & IRFFT (even power-of-two N <= 8192 FP32 / 4096 DS) ----

kernel void rfft_tg_even_f32(
    device const float2* real_in [[buffer(0)]],
    device float2* spec [[buffer(1)]],
    device const float2* fft_twiddles [[buffer(2)]],
    device const float2* half_twiddles [[buffer(3)]],
    constant TgHighRadixParams& p [[buffer(4)]],
    threadgroup float2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint half_n = p.n;
    uint in_base = bid * half_n;
    uint spec_base = bid * (half_n + 1u);
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < half_n; idx += tg_size) {
        sdata[tg_swizzle_f32(metal::reverse_bits(idx) >> shift)] = real_in[in_base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_f32(sdata, fft_twiddles, p, tid, tg_size, false, spec, spec_base);

    for (uint k = tid; k <= half_n; k += tg_size) {
        if (k == 0u) {
            float2 z0 = sdata[tg_swizzle_f32(0u)];
            spec[spec_base] = float2(z0.x + z0.y, 0.0f);
        } else if (k == half_n) {
            float2 z0 = sdata[tg_swizzle_f32(0u)];
            spec[spec_base + half_n] = float2(z0.x - z0.y, 0.0f);
        } else {
            float2 a = sdata[tg_swizzle_f32(k)];
            float2 bval = c_conj(sdata[tg_swizzle_f32(half_n - k)]);
            float2 even_part = 0.5f * (a + bval);
            float2 odd_part = float2(0.5f * (a.y - bval.y), 0.5f * (bval.x - a.x));
            spec[spec_base + k] = even_part + c_mul(odd_part, half_twiddles[k]);
        }
    }
}

kernel void irfft_tg_even_f32(
    device const float2* spec [[buffer(0)]],
    device float2* real_out [[buffer(1)]],
    device const float2* fft_twiddles [[buffer(2)]],
    device const float2* half_twiddles [[buffer(3)]],
    constant TgHighRadixParams& p [[buffer(4)]],
    threadgroup float2* sdata [[threadgroup(0)]],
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
            float dc = spec[spec_base].x;
            float nyq = spec[spec_base + half_n].x;
            packed = float2(dc + nyq, dc - nyq);
        } else {
            float2 a = spec[spec_base + k];
            float2 bval = c_conj(spec[spec_base + (half_n - k)]);
            float2 sum = a + bval;
            float2 diff = a - bval;
            float2 rot = c_mul(diff, c_conj(half_twiddles[k]));
            packed = float2(sum.x - rot.y, sum.y + rot.x);
        }

        sdata[tg_swizzle_f32(metal::reverse_bits(k) >> shift)] = packed;
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_f32(sdata, fft_twiddles, p, tid, tg_size, true, real_out, out_base);
}

kernel void rfft_tg_even_ds(
    device const float4* real_in [[buffer(0)]],
    device float4* spec [[buffer(1)]],
    device const float4* fft_twiddles [[buffer(2)]],
    device const float4* half_twiddles [[buffer(3)]],
    constant TgHighRadixParams& p [[buffer(4)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint half_n = p.n;
    uint in_base = bid * half_n;
    uint spec_base = bid * (half_n + 1u);
    uint shift = 32u - p.log2_n;

    for (uint idx = tid; idx < half_n; idx += tg_size) {
        sdata[tg_swizzle_ds(metal::reverse_bits(idx) >> shift)] = real_in[in_base + idx];
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_ds(sdata, fft_twiddles, p, tid, tg_size, false, spec, spec_base);

    const float2 half_s = float2(0.5f, 0.0f);
    for (uint k = tid; k <= half_n; k += tg_size) {
        if (k == 0u) {
            float4 z0 = sdata[tg_swizzle_ds(0u)];
            float2 re = ds_add(z0.xy, z0.zw);
            spec[spec_base] = float4(re.x, re.y, 0.0f, 0.0f);
        } else if (k == half_n) {
            float4 z0 = sdata[tg_swizzle_ds(0u)];
            float2 re = ds_sub(z0.xy, z0.zw);
            spec[spec_base + half_n] = float4(re.x, re.y, 0.0f, 0.0f);
        } else {
            float4 a = sdata[tg_swizzle_ds(k)];
            float4 bval = cds_conj(sdata[tg_swizzle_ds(half_n - k)]);
            float4 even_part = cds_scale(cds_add(a, bval), half_s);
            float2 odd_re = ds_mul(ds_sub(a.zw, bval.zw), half_s);
            float2 odd_im = ds_mul(ds_sub(bval.xy, a.xy), half_s);
            float4 odd_part = float4(odd_re.x, odd_re.y, odd_im.x, odd_im.y);
            spec[spec_base + k] = cds_add(even_part, cds_mul(odd_part, half_twiddles[k]));
        }
    }
}

kernel void irfft_tg_even_ds(
    device const float4* spec [[buffer(0)]],
    device float4* real_out [[buffer(1)]],
    device const float4* fft_twiddles [[buffer(2)]],
    device const float4* half_twiddles [[buffer(3)]],
    constant TgHighRadixParams& p [[buffer(4)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint half_n = p.n;
    uint spec_base = bid * (half_n + 1u);
    uint out_base = bid * half_n;
    uint shift = 32u - p.log2_n;

    for (uint k = tid; k < half_n; k += tg_size) {
        float4 packed;
        if (k == 0u) {
            float2 dc = spec[spec_base].xy;
            float2 nyq = spec[spec_base + half_n].xy;
            float2 re = ds_add(dc, nyq);
            float2 im = ds_sub(dc, nyq);
            packed = float4(re.x, re.y, im.x, im.y);
        } else {
            float4 a = spec[spec_base + k];
            float4 bval = cds_conj(spec[spec_base + (half_n - k)]);
            float4 sum = cds_add(a, bval);
            float4 diff = cds_sub(a, bval);
            float4 rot = cds_mul(diff, cds_conj(half_twiddles[k]));
            float2 re = ds_sub(sum.xy, rot.zw);
            float2 im = ds_add(sum.zw, rot.xy);
            packed = float4(re.x, re.y, im.x, im.y);
        }

        sdata[tg_swizzle_ds(metal::reverse_bits(k) >> shift)] = packed;
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    tg_high_radix_stages_ds(sdata, fft_twiddles, p, tid, tg_size, true, real_out, out_base);
}
