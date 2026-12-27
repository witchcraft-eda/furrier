// ---- Batched GPU Harmonic Balance Torus Dense Coalesced Scatter & Gather Kernels (FP32 & Double-Single) ----
//
// Dense scatter entries (`uint2` per half-spectrum slot `s in 0..spec_buf_len`):
// - `entry.x == 0u`: Zero (`half_spec[gid] = 0`)
// - `entry.x == 1u`: Direct (`half_spec[gid] = spec[b * num_tones + entry.y]`)
// - `entry.x == 2u`: Conjugated (`half_spec[gid] = conj(spec[b * num_tones + entry.y])`)
// - `entry.x == 3u`: Dc0 (`half_spec[gid] = Complex(spec[b * num_tones + entry.y].re, 0)`)
//
// Gather mapping entries (`uint4` per canonical tone `t in 0..num_tones`):
// - `m.x == 0u`: Direct (`spec_out[gid] = half[base + m.y] * inv_s`)
// - `m.x == 1u`: Conjugated (`spec_out[gid] = conj(half[base + m.y]) * inv_s`)
// - `m.x == 2u`: DcCol (`spec_out[gid] = half[base + m.y] * inv_s`)
// - `m.x == 3u`: Dc0 (`spec_out[gid] = Complex(half[base + 0].re * inv_s, 0)`)

kernel void torus_scatter_dense_f32(
    device const float2* spec [[buffer(0)]],
    device float2* half_spec [[buffer(1)]],
    device const uint2* dense_map [[buffer(2)]],
    constant TorusParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_buf_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_buf_len;
    uint s = gid - b * p.spec_buf_len;
    uint2 entry = dense_map[s];
    uint mode = entry.x;

    if (mode == 0u) {
        half_spec[gid] = float2(0.0f, 0.0f);
    } else {
        float2 v = spec[b * p.num_tones + entry.y];

        if (mode == 1u) {
            half_spec[gid] = v;
        } else if (mode == 2u) {
            half_spec[gid] = c_conj(v);
        } else {
            half_spec[gid] = float2(v.x, 0.0f);
        }
    }
}

kernel void torus_scatter_dense_ds(
    device const float4* spec [[buffer(0)]],
    device float4* half_spec [[buffer(1)]],
    device const uint2* dense_map [[buffer(2)]],
    constant TorusParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_buf_len;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.spec_buf_len;
    uint s = gid - b * p.spec_buf_len;
    uint2 entry = dense_map[s];
    uint mode = entry.x;

    if (mode == 0u) {
        half_spec[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        float4 v = spec[b * p.num_tones + entry.y];

        if (mode == 1u) {
            half_spec[gid] = v;
        } else if (mode == 2u) {
            half_spec[gid] = cds_conj(v);
        } else {
            half_spec[gid] = float4(v.x, v.y, 0.0f, 0.0f);
        }
    }
}

kernel void torus_gather_f32(
    device const float2* half_spec [[buffer(0)]],
    device float2* spec_out [[buffer(1)]],
    device const uint4* mapping [[buffer(2)]],
    constant TorusParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_tones;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.num_tones;
    uint t = gid - b * p.num_tones;
    uint base = b * p.spec_buf_len;

    uint4 m = mapping[t];
    float inv_s = p.inv_s_hi;

    if (m.x == 3u) {
        spec_out[gid] = float2(half_spec[base].x * inv_s, 0.0f);
    } else if (m.x == 1u) {
        float2 z = half_spec[base + m.y];
        spec_out[gid] = float2(z.x * inv_s, -(z.y * inv_s));
    } else {
        float2 z = half_spec[base + m.y];
        spec_out[gid] = float2(z.x * inv_s, z.y * inv_s);
    }
}

kernel void torus_gather_ds(
    device const float4* half_spec [[buffer(0)]],
    device float4* spec_out [[buffer(1)]],
    device const uint4* mapping [[buffer(2)]],
    constant TorusParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.num_tones;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.num_tones;
    uint t = gid - b * p.num_tones;
    uint base = b * p.spec_buf_len;

    uint4 m = mapping[t];
    float2 inv_s = float2(p.inv_s_hi, p.inv_s_lo);

    if (m.x == 3u) {
        float2 re = ds_mul(half_spec[base].xy, inv_s);
        spec_out[gid] = float4(re.x, re.y, 0.0f, 0.0f);
    } else if (m.x == 1u) {
        float4 z = cds_scale(half_spec[base + m.y], inv_s);
        spec_out[gid] = cds_conj(z);
    } else {
        spec_out[gid] = cds_scale(half_spec[base + m.y], inv_s);
    }
}
