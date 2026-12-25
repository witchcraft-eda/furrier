// ---- Bluestein convolution kernels (FP32 & Double-Single) ----

kernel void bluestein_prep_f32(
    device const float2* src [[buffer(0)]],
    device float2* padded [[buffer(1)]],
    device const float2* chirp [[buffer(2)]],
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

        if (p.inverse != 0u) {
            x.y = -x.y;
        }

        padded[gid] = c_mul(x, chirp[i]);
    } else {
        padded[gid] = float2(0.0f, 0.0f);
    }
}

kernel void bluestein_mul_f32(
    device float2* padded [[buffer(0)]],
    device const float2* kernel_fft [[buffer(1)]],
    constant BluesteinParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.m;
    if (gid >= total) {
        return;
    }

    uint i = gid % p.m;
    padded[gid] = c_mul(padded[gid], kernel_fft[i]);
}

kernel void bluestein_finish_f32(
    device const float2* padded [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* chirp [[buffer(2)]],
    constant BluesteinParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint i = gid - b * p.n;

    float2 y = c_mul(padded[b * p.m + i], chirp[i]);

    if (p.inverse != 0u) {
        y.y = -y.y;
    }

    dst[gid] = y * p.scale_hi;
}

kernel void bluestein_prep_ds(
    device const float4* src [[buffer(0)]],
    device float4* padded [[buffer(1)]],
    device const float4* chirp [[buffer(2)]],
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
        float4 x = src[b * p.n + i];

        if (p.inverse != 0u) {
            x = cds_conj(x);
        }

        padded[gid] = cds_mul(x, chirp[i]);
    } else {
        padded[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

kernel void bluestein_mul_ds(
    device float4* padded [[buffer(0)]],
    device const float4* kernel_fft [[buffer(1)]],
    constant BluesteinParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.m;
    if (gid >= total) {
        return;
    }

    uint i = gid % p.m;
    padded[gid] = cds_mul(padded[gid], kernel_fft[i]);
}

kernel void bluestein_finish_ds(
    device const float4* padded [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* chirp [[buffer(2)]],
    constant BluesteinParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint i = gid - b * p.n;

    float4 y = cds_mul(padded[b * p.m + i], chirp[i]);

    if (p.inverse != 0u) {
        y = cds_conj(y);
    }

    dst[gid] = cds_scale(y, float2(p.scale_hi, p.scale_lo));
}
