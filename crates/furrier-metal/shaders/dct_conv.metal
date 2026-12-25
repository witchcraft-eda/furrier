// ---- Batched DCT-II / DCT-III / DST-II / DST-III and Broadcast Complex-Multiply Kernels ----

// Flag bit 0 = is_dst (alternating sign + reversal), bit 1 = is_ortho.

kernel void dct2_reorder_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant DctParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint i = gid % p.n;
    uint base = b * p.n;

    float v = src[base + i];
    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = -v;
    }

    uint dst_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    dst[base + dst_idx] = v;
}

kernel void dct2_reorder_ds(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant DctParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint i = gid % p.n;
    uint base = b * p.n;

    float2 v = src[base + i];
    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = float2(-v.x, -v.y);
    }

    uint dst_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    dst[base + dst_idx] = v;
}

kernel void dct2_post_f32(
    device const float2* spec [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant DctParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid % p.spec_len;
    uint in_base = b * p.spec_len;
    uint out_base = b * p.n;
    bool is_dst = (p.flags & 1u) != 0u;

    if (k == 0u) {
        float y0 = (2.0f * spec[in_base].x) * p.scale0_hi;
        uint o0 = is_dst ? (p.n - 1u) : 0u;
        dst[out_base + o0] = y0;
        return;
    }

    float2 prod = c_mul(spec[in_base + k], twiddles[k]);
    float yk = (2.0f * prod.x) * p.scale_hi;
    uint ok = is_dst ? (p.n - 1u - k) : k;
    dst[out_base + ok] = yk;

    if (2u * k != p.n) {
        float ynk = (-2.0f * prod.y) * p.scale_hi;
        uint onk = is_dst ? (k - 1u) : (p.n - k);
        dst[out_base + onk] = ynk;
    }
}

kernel void dct2_post_ds(
    device const float4* spec [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
    constant DctParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid % p.spec_len;
    uint in_base = b * p.spec_len;
    uint out_base = b * p.n;
    bool is_dst = (p.flags & 1u) != 0u;

    if (k == 0u) {
        float2 s0 = float2(p.scale0_hi, p.scale0_lo);
        float2 re0 = spec[in_base].xy;
        float2 y0 = ds_mul(float2(2.0f * re0.x, 2.0f * re0.y), s0);
        uint o0 = is_dst ? (p.n - 1u) : 0u;
        dst[out_base + o0] = y0;
        return;
    }

    float2 sc = float2(p.scale_hi, p.scale_lo);
    float4 prod = cds_mul(spec[in_base + k], twiddles[k]);
    float2 yk = ds_mul(float2(2.0f * prod.x, 2.0f * prod.y), sc);
    uint ok = is_dst ? (p.n - 1u - k) : k;
    dst[out_base + ok] = yk;

    if (2u * k != p.n) {
        float2 ynk = ds_mul(float2(-2.0f * prod.z, -2.0f * prod.w), sc);
        uint onk = is_dst ? (k - 1u) : (p.n - k);
        dst[out_base + onk] = ynk;
    }
}

kernel void dct3_pre_f32(
    device const float* src [[buffer(0)]],
    device float2* spec [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant DctParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid % p.spec_len;
    uint in_base = b * p.n;
    uint out_base = b * p.spec_len;
    bool is_dst = (p.flags & 1u) != 0u;

    if (k == 0u) {
        uint i0 = is_dst ? (p.n - 1u) : 0u;
        spec[out_base] = float2(src[in_base + i0] * p.scale0_hi, 0.0f);
        return;
    }

    uint ik = is_dst ? (p.n - 1u - k) : k;
    uint ink = is_dst ? (k - 1u) : (p.n - k);
    float2 z = float2(src[in_base + ik], -src[in_base + ink]);
    spec[out_base + k] = c_mul(z, twiddles[k]);
}

kernel void dct3_pre_ds(
    device const float2* src [[buffer(0)]],
    device float4* spec [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
    constant DctParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_len;
    uint k = gid % p.spec_len;
    uint in_base = b * p.n;
    uint out_base = b * p.spec_len;
    bool is_dst = (p.flags & 1u) != 0u;

    if (k == 0u) {
        uint i0 = is_dst ? (p.n - 1u) : 0u;
        float2 s0 = float2(p.scale0_hi, p.scale0_lo);
        float2 dc = ds_mul(src[in_base + i0], s0);
        spec[out_base] = float4(dc.x, dc.y, 0.0f, 0.0f);
        return;
    }

    uint ik = is_dst ? (p.n - 1u - k) : k;
    uint ink = is_dst ? (k - 1u) : (p.n - k);
    float2 re = src[in_base + ik];
    float2 im_raw = src[in_base + ink];
    float4 z = float4(re.x, re.y, -im_raw.x, -im_raw.y);
    spec[out_base + k] = cds_mul(z, twiddles[k]);
}

kernel void dct3_unreorder_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant DctParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint i = gid % p.n;
    uint base = b * p.n;

    uint src_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    float v = src[base + src_idx] * p.scale_hi;

    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = -v;
    }

    dst[base + i] = v;
}

kernel void dct3_unreorder_ds(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant DctParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.n;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n;
    uint i = gid % p.n;
    uint base = b * p.n;

    uint src_idx = ((i & 1u) == 0u) ? (i >> 1) : (p.n - 1u - (i >> 1));
    float2 sc = float2(p.scale_hi, p.scale_lo);
    float2 v = ds_mul(src[base + src_idx], sc);

    if (((p.flags & 1u) != 0u) && ((i & 1u) != 0u)) {
        v = float2(-v.x, -v.y);
    }

    dst[base + i] = v;
}

kernel void cmul_broadcast_f32(
    device float2* data [[buffer(0)]],
    device const float2* kernel_spec [[buffer(1)]],
    constant CmulBroadcastParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total) {
        return;
    }

    uint k = gid % p.spec_len;
    float2 w = kernel_spec[k];

    if (p.conjugate != 0u) {
        w.y = -w.y;
    }

    data[gid] = c_mul(data[gid], w);
}

kernel void cmul_broadcast_ds(
    device float4* data [[buffer(0)]],
    device const float4* kernel_spec [[buffer(1)]],
    constant CmulBroadcastParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total) {
        return;
    }

    uint k = gid % p.spec_len;
    float4 w = kernel_spec[k];

    if (p.conjugate != 0u) {
        w = cds_conj(w);
    }

    data[gid] = cds_mul(data[gid], w);
}
