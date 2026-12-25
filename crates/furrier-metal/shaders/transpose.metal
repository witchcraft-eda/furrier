// ---- Batched bank-conflict-free 16x16 tiled transpose & four-step twiddle kernels ----

kernel void transpose_2d_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    threadgroup float2 tile[16][17];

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

kernel void transpose_2d_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    threadgroup float4 tile[16][17];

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

kernel void transpose_real_2d_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    threadgroup float tile[16][17];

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

kernel void transpose_real_2d_ds(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant TransposeParams& p [[buffer(2)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    threadgroup float2 tile[16][17];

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

// Batched four-step inter-factor twiddle multiply: data[b * mat_len + k] *= tw[k] (or conj(tw[k])).
kernel void four_step_twiddle_f32(
    device float2* data [[buffer(0)]],
    device const float2* twiddles [[buffer(1)]],
    constant FourStepTwiddleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total) {
        return;
    }

    uint k = gid % p.mat_len;
    float2 w = twiddles[k];

    if (p.inverse != 0u) {
        w.y = -w.y;
    }

    data[gid] = c_mul(data[gid], w);
}

kernel void four_step_twiddle_ds(
    device float4* data [[buffer(0)]],
    device const float4* twiddles [[buffer(1)]],
    constant FourStepTwiddleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.total) {
        return;
    }

    uint k = gid % p.mat_len;
    float4 w = twiddles[k];

    if (p.inverse != 0u) {
        w = cds_conj(w);
    }

    data[gid] = cds_mul(data[gid], w);
}
