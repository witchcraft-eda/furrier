// ---- Batched GPU Harmonic Balance Torus Zero / Scatter / Gather Kernels (FP32 & Double-Single) ----
//
// Mapping entries (`uint4` per canonical tone `t in 0..num_tones`):
// - `m.x == 0u`: Direct (`half[base + m.y] <-> spec[gid]`)
// - `m.x == 1u`: Conjugated (`half[base + m.y] <-> conj(spec[gid])`)
// - `m.x == 2u`: DcCol (`half[base + m.y] = v`, `half[base + m.z] = conj(v)` on scatter;
//                       `spec_out[gid] = half[base + m.y] * inv_s` on gather)
// - `m.x == 3u`: Dc0 (`half[base + 0] = Complex(v.re, 0)` on scatter;
//                     `spec_out[gid] = Complex(half[base + 0].re * inv_s, 0)` on gather)

kernel void zero_complex_f32(
    device float2* buf [[buffer(0)]],
    constant TorusParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_buf_len;
    if (gid >= total) {
        return;
    }

    buf[gid] = float2(0.0f, 0.0f);
}

kernel void zero_complex_ds(
    device float4* buf [[buffer(0)]],
    constant TorusParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.batch * p.spec_buf_len;
    if (gid >= total) {
        return;
    }

    buf[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}

kernel void torus_scatter_f32(
    device const float2* spec [[buffer(0)]],
    device float2* half_spec [[buffer(1)]],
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

    float2 v = spec[gid];
    uint4 m = mapping[t];

    if (m.x == 3u) {
        half_spec[base] = float2(v.x, 0.0f);
    } else if (m.x == 0u) {
        half_spec[base + m.y] = v;
    } else if (m.x == 1u) {
        half_spec[base + m.y] = c_conj(v);
    } else {
        half_spec[base + m.y] = v;
        half_spec[base + m.z] = c_conj(v);
    }
}

kernel void torus_scatter_ds(
    device const float4* spec [[buffer(0)]],
    device float4* half_spec [[buffer(1)]],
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

    float4 v = spec[gid];
    uint4 m = mapping[t];

    if (m.x == 3u) {
        half_spec[base] = float4(v.x, v.y, 0.0f, 0.0f);
    } else if (m.x == 0u) {
        half_spec[base + m.y] = v;
    } else if (m.x == 1u) {
        half_spec[base + m.y] = cds_conj(v);
    } else {
        half_spec[base + m.y] = v;
        half_spec[base + m.z] = cds_conj(v);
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
