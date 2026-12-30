// ---- Single-Pass Fused On-Chip Threadgroup-SRAM 1D Convolution, Overlap-Add, and 2D OLS ----
//
// Fuses `pad/window -> forward RFFT -> complex kernel multiply -> inverse RFFT -> write/overlap-add`
// inside a single threadgroup-SRAM pass (`32 <= N <= 8192` FP32, `32 <= N <= 4096` DS),
// eliminating both intermediate spectrum DRAM round-trips and global scratch allocations.

inline void atomic_add_f32(device metal::atomic_uint* addr, float val) {
    uint expected = metal::atomic_load_explicit(addr, metal::memory_order_relaxed);

    while (true) {
        float next_f = as_type<float>(expected) + val;
        uint desired = as_type<uint>(next_f);

        if (metal::atomic_compare_exchange_weak_explicit(
                addr,
                &expected,
                desired,
                metal::memory_order_relaxed,
                metal::memory_order_relaxed)) {
            break;
        }
    }
}

inline void conv1d_tg_sram_core_f32(
    device const float* src,
    device const float* window,
    device const float2* kernel_spec,
    device const float2* fft_twiddles,
    device const float2* half_twiddles,
    constant Conv1dTgParams& p,
    threadgroup float2* sdata,
    uint frame,
    uint tid,
    uint tg_size,
    bool direct_full_write,
    device float2* full_dst)
{
    uint half_n = p.half_n;
    uint shift = 32u - p.log2_half;
    bool has_win = (p.flags & 1u) != 0u;

    uint src_base = frame * p.src_stride;
    uint avail = (src_base < p.total_src) ? metal::min(p.src_len, p.total_src - src_base) : 0u;

    for (uint idx = tid; idx < half_n; idx += tg_size) {
        uint i0 = idx << 1;
        uint i1 = i0 + 1u;

        float r0 = (i0 < avail) ? src[src_base + i0] : 0.0f;
        float r1 = (i1 < avail) ? src[src_base + i1] : 0.0f;

        if (has_win) {
            if (i0 < avail) { r0 *= window[i0]; }
            if (i1 < avail) { r1 *= window[i1]; }
        }

        sdata[tg_swizzle_f32(metal::reverse_bits(idx) >> shift)] = float2(r0, r1);
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    TgHighRadixParams hp;
    hp.n = half_n;
    hp.log2_n = p.log2_half;
    hp.num_stages = p.num_stages;
    hp.inverse = 0u;
    hp.scale_hi = 1.0f;
    hp.scale_lo = 0.0f;
    hp._pad0 = 0u;
    hp._pad1 = 0u;
    for (uint s = 0u; s < 6u; ++s) {
        hp.radices[s] = p.radices[s];
    }
    hp._pad2 = 0u;
    hp._pad3 = 0u;

    // 1. Forward half-length complex FFT in SRAM.
    tg_high_radix_stages_f32(sdata, fft_twiddles, hp, tid, tg_size, false, full_dst, 0u);

    // 2. In-place Hermitian unpack -> complex kernel multiply -> IRFFT pack in SRAM.
    uint quarter = half_n >> 1;

    for (uint k = tid; k <= quarter; k += tg_size) {
        if (k == 0u) {
            float2 z0 = sdata[tg_swizzle_f32(0u)];
            float dc = (z0.x + z0.y) * kernel_spec[0].x;
            float nyq = (z0.x - z0.y) * kernel_spec[half_n].x;
            sdata[tg_swizzle_f32(0u)] = float2(dc + nyq, dc - nyq);
        } else if (k == quarter) {
            uint slot = tg_swizzle_f32(quarter);
            float2 zm = sdata[slot];
            float2 yq = c_mul(c_conj(zm), kernel_spec[quarter]);
            sdata[slot] = float2(2.0f * yq.x, -2.0f * yq.y);
        } else {
            uint k2 = half_n - k;
            uint s1 = tg_swizzle_f32(k);
            uint s2 = tg_swizzle_f32(k2);

            float2 z1 = sdata[s1];
            float2 z2 = sdata[s2];
            float2 w = half_twiddles[k];

            float2 b1 = c_conj(z2);
            float2 even_p = 0.5f * (z1 + b1);
            float2 odd_p = float2(0.5f * (z1.y - b1.y), 0.5f * (b1.x - z1.x));
            float2 ow = c_mul(odd_p, w);

            float2 xk = even_p + ow;
            float2 xk2 = c_conj(even_p - ow);

            float2 yk = c_mul(xk, kernel_spec[k]);
            float2 yk2 = c_mul(xk2, kernel_spec[k2]);

            float2 by = c_conj(yk2);
            float2 sum_y = yk + by;
            float2 diff_y = yk - by;
            float2 rot_y = c_mul(diff_y, c_conj(w));

            sdata[s1] = float2(sum_y.x - rot_y.y, sum_y.y + rot_y.x);
            sdata[s2] = float2(sum_y.x + rot_y.y, -sum_y.y + rot_y.x);
        }
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // 3. In-place bit-reversal permutation on SRAM before inverse DIT stages.
    for (uint idx = tid; idx < half_n; idx += tg_size) {
        uint rev = metal::reverse_bits(idx) >> shift;
        if (idx < rev) {
            uint sa = tg_swizzle_f32(idx);
            uint sb = tg_swizzle_f32(rev);
            float2 tmp = sdata[sa];
            sdata[sa] = sdata[sb];
            sdata[sb] = tmp;
        }
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    // 4. Inverse half-length complex FFT in SRAM.
    hp.inverse = 1u;
    hp.scale_hi = direct_full_write ? p.inv_n_hi : 1.0f;

    tg_high_radix_stages_f32(
        sdata,
        fft_twiddles,
        hp,
        tid,
        tg_size,
        direct_full_write,
        full_dst,
        frame * half_n);
}

kernel void conv1d_tg_fused_f32(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float2* kernel_spec [[buffer(2)]],
    device const float2* fft_twiddles [[buffer(3)]],
    device const float2* half_twiddles [[buffer(4)]],
    device const float* window [[buffer(5)]],
    constant Conv1dTgParams& p [[buffer(6)]],
    threadgroup float2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint frame = p.frame_offset + bid * p.frame_step;
    bool direct_full = (p.flags & 2u) != 0u;

    conv1d_tg_sram_core_f32(
        src,
        window,
        kernel_spec,
        fft_twiddles,
        half_twiddles,
        p,
        sdata,
        frame,
        tid,
        tg_size,
        direct_full,
        (device float2*)dst);

    if (direct_full) {
        return;
    }

    uint out_base = frame * p.out_stride;
    uint out_avail = (out_base < p.total_out) ? metal::min(p.out_len, p.total_out - out_base) : 0u;
    float scale = p.inv_n_hi;

    for (uint i = tid; i < out_avail; i += tg_size) {
        float2 pair = sdata[tg_swizzle_f32(i >> 1)];
        dst[out_base + i] = (((i & 1u) == 0u) ? pair.x : pair.y) * scale;
    }
}

kernel void conv1d_tg_ola_f32(
    device const float* src [[buffer(0)]],
    device metal::atomic_uint* dst [[buffer(1)]],
    device const float2* kernel_spec [[buffer(2)]],
    device const float2* fft_twiddles [[buffer(3)]],
    device const float2* half_twiddles [[buffer(4)]],
    device const float* window [[buffer(5)]],
    constant Conv1dTgParams& p [[buffer(6)]],
    threadgroup float2* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint frame = p.frame_offset + bid * p.frame_step;

    conv1d_tg_sram_core_f32(
        src,
        window,
        kernel_spec,
        fft_twiddles,
        half_twiddles,
        p,
        sdata,
        frame,
        tid,
        tg_size,
        false,
        (device float2*)0);

    uint out_base = frame * p.out_stride;
    uint out_avail = (out_base < p.total_out) ? metal::min(p.out_len, p.total_out - out_base) : 0u;
    float scale = p.inv_n_hi;

    for (uint i = tid; i < out_avail; i += tg_size) {
        float2 pair = sdata[tg_swizzle_f32(i >> 1)];
        float val = (((i & 1u) == 0u) ? pair.x : pair.y) * scale;
        atomic_add_f32(&dst[out_base + i], val);
    }
}

inline void conv1d_tg_sram_core_ds(
    device const float2* src,
    device const float2* window,
    device const float4* kernel_spec,
    device const float4* fft_twiddles,
    device const float4* half_twiddles,
    constant Conv1dTgParams& p,
    threadgroup float4* sdata,
    uint frame,
    uint tid,
    uint tg_size,
    bool direct_full_write,
    device float4* full_dst)
{
    uint half_n = p.half_n;
    uint shift = 32u - p.log2_half;
    bool has_win = (p.flags & 1u) != 0u;

    uint src_base = frame * p.src_stride;
    uint avail = (src_base < p.total_src) ? metal::min(p.src_len, p.total_src - src_base) : 0u;

    for (uint idx = tid; idx < half_n; idx += tg_size) {
        uint i0 = idx << 1;
        uint i1 = i0 + 1u;

        float2 r0 = (i0 < avail) ? src[src_base + i0] : float2(0.0f, 0.0f);
        float2 r1 = (i1 < avail) ? src[src_base + i1] : float2(0.0f, 0.0f);

        if (has_win) {
            if (i0 < avail) { r0 = fft_ds_mul(r0, window[i0]); }
            if (i1 < avail) { r1 = fft_ds_mul(r1, window[i1]); }
        }

        sdata[tg_swizzle_ds(metal::reverse_bits(idx) >> shift)] = float4(r0.x, r0.y, r1.x, r1.y);
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    TgHighRadixParams hp;
    hp.n = half_n;
    hp.log2_n = p.log2_half;
    hp.num_stages = p.num_stages;
    hp.inverse = 0u;
    hp.scale_hi = 1.0f;
    hp.scale_lo = 0.0f;
    hp._pad0 = 0u;
    hp._pad1 = 0u;
    for (uint s = 0u; s < 6u; ++s) {
        hp.radices[s] = p.radices[s];
    }
    hp._pad2 = 0u;
    hp._pad3 = 0u;

    tg_high_radix_stages_ds(sdata, fft_twiddles, hp, tid, tg_size, false, full_dst, 0u);

    uint quarter = half_n >> 1;

    for (uint k = tid; k <= quarter; k += tg_size) {
        if (k == 0u) {
            float4 z0 = sdata[tg_swizzle_ds(0u)];
            float2 dc = fft_ds_mul(fft_ds_add(z0.xy, z0.zw), kernel_spec[0].xy);
            float2 nyq = fft_ds_mul(fft_ds_sub(z0.xy, z0.zw), kernel_spec[half_n].xy);
            float2 re = fft_ds_add(dc, nyq);
            float2 im = fft_ds_sub(dc, nyq);
            sdata[tg_swizzle_ds(0u)] = float4(re.x, re.y, im.x, im.y);
        } else if (k == quarter) {
            uint slot = tg_swizzle_ds(quarter);
            float4 zm = sdata[slot];
            float4 yq = cds_mul(cds_conj(zm), kernel_spec[quarter]);
            sdata[slot] = float4(2.0f * yq.x, 2.0f * yq.y, -2.0f * yq.z, -2.0f * yq.w);
        } else {
            uint k2 = half_n - k;
            uint s1 = tg_swizzle_ds(k);
            uint s2 = tg_swizzle_ds(k2);

            float4 z1 = sdata[s1];
            float4 z2 = sdata[s2];
            float4 w = half_twiddles[k];

            float4 b1 = cds_conj(z2);
            float4 even_p = cds_add(z1, b1) * 0.5f;
            float2 odd_re = fft_ds_sub(z1.zw, b1.zw) * 0.5f;
            float2 odd_im = fft_ds_sub(b1.xy, z1.xy) * 0.5f;
            float4 odd_p = float4(odd_re.x, odd_re.y, odd_im.x, odd_im.y);
            float4 ow = cds_mul(odd_p, w);

            float4 xk = cds_add(even_p, ow);
            float4 xk2 = cds_conj(cds_sub(even_p, ow));

            float4 yk = cds_mul(xk, kernel_spec[k]);
            float4 yk2 = cds_mul(xk2, kernel_spec[k2]);

            float4 by = cds_conj(yk2);
            float4 sum_y = cds_add(yk, by);
            float4 diff_y = cds_sub(yk, by);
            float4 rot_y = cds_mul(diff_y, cds_conj(w));

            float2 r1_re = fft_ds_sub(sum_y.xy, rot_y.zw);
            float2 r1_im = fft_ds_add(sum_y.zw, rot_y.xy);

            float2 r2_re = fft_ds_add(sum_y.xy, rot_y.zw);
            float2 r2_im = fft_ds_sub(rot_y.xy, sum_y.zw);

            sdata[s1] = float4(r1_re.x, r1_re.y, r1_im.x, r1_im.y);
            sdata[s2] = float4(r2_re.x, r2_re.y, r2_im.x, r2_im.y);
        }
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < half_n; idx += tg_size) {
        uint rev = metal::reverse_bits(idx) >> shift;
        if (idx < rev) {
            uint sa = tg_swizzle_ds(idx);
            uint sb = tg_swizzle_ds(rev);
            float4 tmp = sdata[sa];
            sdata[sa] = sdata[sb];
            sdata[sb] = tmp;
        }
    }

    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    hp.inverse = 1u;
    hp.scale_hi = direct_full_write ? p.inv_n_hi : 1.0f;
    hp.scale_lo = direct_full_write ? p.inv_n_lo : 0.0f;

    tg_high_radix_stages_ds(
        sdata,
        fft_twiddles,
        hp,
        tid,
        tg_size,
        direct_full_write,
        full_dst,
        frame * half_n);
}

kernel void conv1d_tg_fused_ds(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float4* kernel_spec [[buffer(2)]],
    device const float4* fft_twiddles [[buffer(3)]],
    device const float4* half_twiddles [[buffer(4)]],
    device const float2* window [[buffer(5)]],
    constant Conv1dTgParams& p [[buffer(6)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint frame = p.frame_offset + bid * p.frame_step;
    bool direct_full = (p.flags & 2u) != 0u;

    conv1d_tg_sram_core_ds(
        src,
        window,
        kernel_spec,
        fft_twiddles,
        half_twiddles,
        p,
        sdata,
        frame,
        tid,
        tg_size,
        direct_full,
        (device float4*)dst);

    if (direct_full) {
        return;
    }

    uint out_base = frame * p.out_stride;
    uint out_avail = (out_base < p.total_out) ? metal::min(p.out_len, p.total_out - out_base) : 0u;
    float2 scale = float2(p.inv_n_hi, p.inv_n_lo);

    for (uint i = tid; i < out_avail; i += tg_size) {
        float4 pair = sdata[tg_swizzle_ds(i >> 1)];
        float2 lane = ((i & 1u) == 0u) ? pair.xy : pair.zw;
        dst[out_base + i] = fft_ds_mul(lane, scale);
    }
}

kernel void conv1d_tg_ola_ds(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float4* kernel_spec [[buffer(2)]],
    device const float4* fft_twiddles [[buffer(3)]],
    device const float4* half_twiddles [[buffer(4)]],
    device const float2* window [[buffer(5)]],
    constant Conv1dTgParams& p [[buffer(6)]],
    threadgroup float4* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint bid [[threadgroup_position_in_grid]])
{
    uint frame = p.frame_offset + bid * p.frame_step;

    conv1d_tg_sram_core_ds(
        src,
        window,
        kernel_spec,
        fft_twiddles,
        half_twiddles,
        p,
        sdata,
        frame,
        tid,
        tg_size,
        false,
        (device float4*)0);

    uint out_base = frame * p.out_stride;
    uint out_avail = (out_base < p.total_out) ? metal::min(p.out_len, p.total_out - out_base) : 0u;
    float2 scale = float2(p.inv_n_hi, p.inv_n_lo);

    for (uint i = tid; i < out_avail; i += tg_size) {
        float4 pair = sdata[tg_swizzle_ds(i >> 1)];
        float2 lane = ((i & 1u) == 0u) ? pair.xy : pair.zw;
        dst[out_base + i] = fft_ds_add(dst[out_base + i], fft_ds_mul(lane, scale));
    }
}

kernel void zero_real_f32(
    device float* dst [[buffer(0)]],
    constant ZeroFillParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = 0.0f;
}

kernel void zero_real_ds(
    device float2* dst [[buffer(0)]],
    constant ZeroFillParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = float2(0.0f, 0.0f);
}

// ---- 2D Tiled Overlap-Save Gather & Scatter Kernels (FP32 & Double-Single) ----

kernel void conv2d_ols_gather_f32(
    device const float* src [[buffer(0)]],
    device float* tiles [[buffer(1)]],
    constant Conv2dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint tile_elems = p.tile_h * p.tile_w;
    uint tiles_per_img = p.tiles_y * p.tiles_x;
    uint total = p.batch * tiles_per_img * tile_elems;
    if (gid >= total) {
        return;
    }

    uint tile_idx = gid / tile_elems;
    uint rem = gid - tile_idx * tile_elems;
    uint ty = rem / p.tile_w;
    uint tx = rem - ty * p.tile_w;

    uint b = tile_idx / tiles_per_img;
    uint t_local = tile_idx - b * tiles_per_img;
    uint by = t_local / p.tiles_x;
    uint bx = t_local - by * p.tiles_x;

    int sy = int(p.out_y0 + by * p.valid_h + ty) - int(p.k_rows - 1u);
    int sx = int(p.out_x0 + bx * p.valid_w + tx) - int(p.k_cols - 1u);

    if (sy >= 0 && sy < int(p.in_rows) && sx >= 0 && sx < int(p.in_cols)) {
        uint img_base = b * p.in_rows * p.in_cols;
        tiles[gid] = src[img_base + uint(sy) * p.in_cols + uint(sx)];
    } else {
        tiles[gid] = 0.0f;
    }
}

kernel void conv2d_ols_scatter_f32(
    device const float* tiles [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Conv2dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint out_elems = p.out_rows * p.out_cols;
    uint total = p.batch * out_elems;
    if (gid >= total) {
        return;
    }

    uint b = gid / out_elems;
    uint rem = gid - b * out_elems;
    uint oy = rem / p.out_cols;
    uint ox = rem - oy * p.out_cols;

    uint by = oy / p.valid_h;
    uint ly = oy - by * p.valid_h;
    uint bx = ox / p.valid_w;
    uint lx = ox - bx * p.valid_w;

    uint ty = ly + (p.k_rows - 1u);
    uint tx = lx + (p.k_cols - 1u);

    uint tiles_per_img = p.tiles_y * p.tiles_x;
    uint tile_idx = b * tiles_per_img + by * p.tiles_x + bx;
    uint tile_base = tile_idx * (p.tile_h * p.tile_w);

    dst[gid] = tiles[tile_base + ty * p.tile_w + tx];
}

kernel void conv2d_ols_gather_ds(
    device const float2* src [[buffer(0)]],
    device float2* tiles [[buffer(1)]],
    constant Conv2dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint tile_elems = p.tile_h * p.tile_w;
    uint tiles_per_img = p.tiles_y * p.tiles_x;
    uint total = p.batch * tiles_per_img * tile_elems;
    if (gid >= total) {
        return;
    }

    uint tile_idx = gid / tile_elems;
    uint rem = gid - tile_idx * tile_elems;
    uint ty = rem / p.tile_w;
    uint tx = rem - ty * p.tile_w;

    uint b = tile_idx / tiles_per_img;
    uint t_local = tile_idx - b * tiles_per_img;
    uint by = t_local / p.tiles_x;
    uint bx = t_local - by * p.tiles_x;

    int sy = int(p.out_y0 + by * p.valid_h + ty) - int(p.k_rows - 1u);
    int sx = int(p.out_x0 + bx * p.valid_w + tx) - int(p.k_cols - 1u);

    if (sy >= 0 && sy < int(p.in_rows) && sx >= 0 && sx < int(p.in_cols)) {
        uint img_base = b * p.in_rows * p.in_cols;
        tiles[gid] = src[img_base + uint(sy) * p.in_cols + uint(sx)];
    } else {
        tiles[gid] = float2(0.0f, 0.0f);
    }
}

kernel void conv2d_ols_scatter_ds(
    device const float2* tiles [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant Conv2dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint out_elems = p.out_rows * p.out_cols;
    uint total = p.batch * out_elems;
    if (gid >= total) {
        return;
    }

    uint b = gid / out_elems;
    uint rem = gid - b * out_elems;
    uint oy = rem / p.out_cols;
    uint ox = rem - oy * p.out_cols;

    uint by = oy / p.valid_h;
    uint ly = oy - by * p.valid_h;
    uint bx = ox / p.valid_w;
    uint lx = ox - bx * p.valid_w;

    uint ty = ly + (p.k_rows - 1u);
    uint tx = lx + (p.k_cols - 1u);

    uint tiles_per_img = p.tiles_y * p.tiles_x;
    uint tile_idx = b * tiles_per_img + by * p.tiles_x + bx;
    uint tile_base = tile_idx * (p.tile_h * p.tile_w);

    dst[gid] = tiles[tile_base + ty * p.tile_w + tx];
}

// ---- 3D Tiled Overlap-Save Gather & Scatter Kernels (FP32 & Double-Single) ----

kernel void conv3d_ols_gather_f32(
    device const float* src [[buffer(0)]],
    device float* tiles [[buffer(1)]],
    constant Conv3dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint tile_plane = p.tile_d1 * p.tile_d2;
    uint tile_elems = p.tile_d0 * tile_plane;
    uint tiles_plane = p.tiles_1 * p.tiles_2;
    uint tiles_per_vol = p.tiles_0 * tiles_plane;
    uint total = p.batch * tiles_per_vol * tile_elems;
    if (gid >= total) {
        return;
    }

    uint tile_idx = gid / tile_elems;
    uint rem = gid - tile_idx * tile_elems;
    uint tz = rem / tile_plane;
    uint rem_xy = rem - tz * tile_plane;
    uint ty = rem_xy / p.tile_d2;
    uint tx = rem_xy - ty * p.tile_d2;

    uint b = tile_idx / tiles_per_vol;
    uint t_local = tile_idx - b * tiles_per_vol;
    uint bz = t_local / tiles_plane;
    uint t_xy = t_local - bz * tiles_plane;
    uint by = t_xy / p.tiles_2;
    uint bx = t_xy - by * p.tiles_2;

    int sz = int(p.out_z0 + bz * p.valid_d0 + tz) - int(p.k_d0 - 1u);
    int sy = int(p.out_y0 + by * p.valid_d1 + ty) - int(p.k_d1 - 1u);
    int sx = int(p.out_x0 + bx * p.valid_d2 + tx) - int(p.k_d2 - 1u);

    if (sz >= 0 && sz < int(p.in_d0)
        && sy >= 0 && sy < int(p.in_d1)
        && sx >= 0 && sx < int(p.in_d2))
    {
        uint in_plane = p.in_d1 * p.in_d2;
        uint vol_base = b * p.in_d0 * in_plane;
        tiles[gid] = src[vol_base + uint(sz) * in_plane + uint(sy) * p.in_d2 + uint(sx)];
    } else {
        tiles[gid] = 0.0f;
    }
}

kernel void conv3d_ols_scatter_f32(
    device const float* tiles [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant Conv3dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint out_plane = p.out_d1 * p.out_d2;
    uint out_elems = p.out_d0 * out_plane;
    uint total = p.batch * out_elems;
    if (gid >= total) {
        return;
    }

    uint b = gid / out_elems;
    uint rem = gid - b * out_elems;
    uint oz = rem / out_plane;
    uint rem_xy = rem - oz * out_plane;
    uint oy = rem_xy / p.out_d2;
    uint ox = rem_xy - oy * p.out_d2;

    uint bz = oz / p.valid_d0;
    uint lz = oz - bz * p.valid_d0;
    uint by = oy / p.valid_d1;
    uint ly = oy - by * p.valid_d1;
    uint bx = ox / p.valid_d2;
    uint lx = ox - bx * p.valid_d2;

    uint tz = lz + (p.k_d0 - 1u);
    uint ty = ly + (p.k_d1 - 1u);
    uint tx = lx + (p.k_d2 - 1u);

    uint tiles_plane = p.tiles_1 * p.tiles_2;
    uint tiles_per_vol = p.tiles_0 * tiles_plane;
    uint tile_idx = b * tiles_per_vol + bz * tiles_plane + by * p.tiles_2 + bx;
    uint tile_plane = p.tile_d1 * p.tile_d2;
    uint tile_base = tile_idx * (p.tile_d0 * tile_plane);

    dst[gid] = tiles[tile_base + tz * tile_plane + ty * p.tile_d2 + tx];
}

kernel void conv3d_ols_gather_ds(
    device const float2* src [[buffer(0)]],
    device float2* tiles [[buffer(1)]],
    constant Conv3dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint tile_plane = p.tile_d1 * p.tile_d2;
    uint tile_elems = p.tile_d0 * tile_plane;
    uint tiles_plane = p.tiles_1 * p.tiles_2;
    uint tiles_per_vol = p.tiles_0 * tiles_plane;
    uint total = p.batch * tiles_per_vol * tile_elems;
    if (gid >= total) {
        return;
    }

    uint tile_idx = gid / tile_elems;
    uint rem = gid - tile_idx * tile_elems;
    uint tz = rem / tile_plane;
    uint rem_xy = rem - tz * tile_plane;
    uint ty = rem_xy / p.tile_d2;
    uint tx = rem_xy - ty * p.tile_d2;

    uint b = tile_idx / tiles_per_vol;
    uint t_local = tile_idx - b * tiles_per_vol;
    uint bz = t_local / tiles_plane;
    uint t_xy = t_local - bz * tiles_plane;
    uint by = t_xy / p.tiles_2;
    uint bx = t_xy - by * p.tiles_2;

    int sz = int(p.out_z0 + bz * p.valid_d0 + tz) - int(p.k_d0 - 1u);
    int sy = int(p.out_y0 + by * p.valid_d1 + ty) - int(p.k_d1 - 1u);
    int sx = int(p.out_x0 + bx * p.valid_d2 + tx) - int(p.k_d2 - 1u);

    if (sz >= 0 && sz < int(p.in_d0)
        && sy >= 0 && sy < int(p.in_d1)
        && sx >= 0 && sx < int(p.in_d2))
    {
        uint in_plane = p.in_d1 * p.in_d2;
        uint vol_base = b * p.in_d0 * in_plane;
        tiles[gid] = src[vol_base + uint(sz) * in_plane + uint(sy) * p.in_d2 + uint(sx)];
    } else {
        tiles[gid] = float2(0.0f, 0.0f);
    }
}

kernel void conv3d_ols_scatter_ds(
    device const float2* tiles [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant Conv3dOlsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint out_plane = p.out_d1 * p.out_d2;
    uint out_elems = p.out_d0 * out_plane;
    uint total = p.batch * out_elems;
    if (gid >= total) {
        return;
    }

    uint b = gid / out_elems;
    uint rem = gid - b * out_elems;
    uint oz = rem / out_plane;
    uint rem_xy = rem - oz * out_plane;
    uint oy = rem_xy / p.out_d2;
    uint ox = rem_xy - oy * p.out_d2;

    uint bz = oz / p.valid_d0;
    uint lz = oz - bz * p.valid_d0;
    uint by = oy / p.valid_d1;
    uint ly = oy - by * p.valid_d1;
    uint bx = ox / p.valid_d2;
    uint lx = ox - bx * p.valid_d2;

    uint tz = lz + (p.k_d0 - 1u);
    uint ty = ly + (p.k_d1 - 1u);
    uint tx = lx + (p.k_d2 - 1u);

    uint tiles_plane = p.tiles_1 * p.tiles_2;
    uint tiles_per_vol = p.tiles_0 * tiles_plane;
    uint tile_idx = b * tiles_per_vol + bz * tiles_plane + by * p.tiles_2 + bx;
    uint tile_plane = p.tile_d1 * p.tile_d2;
    uint tile_base = tile_idx * (p.tile_d0 * tile_plane);

    dst[gid] = tiles[tile_base + tz * tile_plane + ty * p.tile_d2 + tx];
}
