// ---- Race-Free Bin-Sorted 1D/2D/3D NUFFT Kernels (FP32 & ~48-bit Double-Single) ----
//
// Type-1 spreading uses voxel-centric periodic neighbor-bin gathering with zero atomics,
// giving 100% deterministic accumulation in both FP32 (`float2`) and ~48-bit DS (`float4`).
// Type-2 interpolation uses point-centric separable ES weight evaluation matching the exact
// same strict support predicate `|d| < w / 2` for exact discrete adjointness.

inline uint nufft_neighbor_bin(uint b_m, uint nb, uint slot) {
    if (nb == 1u) {
        return 0u;
    }

    if (nb == 2u) {
        return slot;
    }

    if (slot == 0u) {
        return (b_m == 0u) ? (nb - 1u) : (b_m - 1u);
    }

    if (slot == 1u) {
        return b_m;
    }

    return (b_m + 1u == nb) ? 0u : (b_m + 1u);
}

inline int nufft_grid_to_mode(uint m, uint n, uint nf) {
    uint half_n = n >> 1u;
    uint pos_limit = n - half_n;

    if (m < pos_limit) {
        return int(m + half_n);
    }

    uint neg_start = nf - half_n;
    if (m >= neg_start) {
        return int(m - neg_start);
    }

    return -1;
}

inline uint nufft_mode_to_grid(uint idx, uint n, uint nf) {
    uint half_n = n >> 1u;
    return (idx < half_n) ? (nf + idx - half_n) : (idx - half_n);
}

inline float nufft_wrap_diff_f32(float m, float u, float nf, float half_nf) {
    float d = m - u;

    if (d > half_nf) {
        d -= nf;
    } else if (d < -half_nf) {
        d += nf;
    }

    return d;
}

inline float nufft_es_weight_f32(float d, float inv_half_w, float beta) {
    float z = d * inv_half_w;
    float omz2 = 1.0f - z * z;

    if (omz2 <= 0.0f) {
        return 0.0f;
    }

    return metal::exp(beta * (metal::sqrt(omz2) - 1.0f));
}

inline float2 nufft_wrap_diff_ds(float m, float2 u, float2 nf_ds, float half_nf) {
    float2 d = ds_sub(float2(m, 0.0f), u);

    if (d.x > half_nf) {
        d = ds_sub(d, nf_ds);
    } else if (d.x < -half_nf) {
        d = ds_add(d, nf_ds);
    }

    return d;
}

inline float2 nufft_es_weight_ds(float2 d, float2 inv_half_w, float2 beta) {
    float2 z = ds_mul(d, inv_half_w);
    float2 omz2 = ds_sub(float2(1.0f, 0.0f), ds_mul(z, z));

    if (omz2.x <= 0.0f) {
        return float2(0.0f, 0.0f);
    }

    float2 s = ds_sub(ds_sqrt(omz2), float2(1.0f, 0.0f));
    return ds_exp(ds_mul(beta, s));
}

inline int nufft_ds_ceil_to_int(float2 v) {
    float c = metal::ceil(v.x);

    if (c == v.x && v.y > 0.0f) {
        c += 1.0f;
    }

    return int(c);
}

inline uint nufft_wrap_start(int i0, uint nf) {
    int nfi = int(nf);

    if (i0 < 0) {
        return uint(i0 + nfi);
    }

    if (i0 >= nfi) {
        return uint(i0 - nfi);
    }

    return uint(i0);
}

// ============================================================================
// 1D NUFFT Kernels — FP32
// ============================================================================

kernel void nufft_spread_1d_f32(
    device const float* u0_sorted [[buffer(0)]],
    device const float2* c_sorted [[buffer(1)]],
    device const uint* bin_offsets [[buffer(2)]],
    device float2* fine_grid [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.nf0) {
        return;
    }

    uint b_m = metal::min(gid / p.bin_size0, p.nb0 - 1u);
    uint n_nb = metal::min(p.nb0, 3u);
    float m_f = float(gid);
    float nf_f = float(p.nf0);
    float half_nf = 0.5f * nf_f;
    float hw = p.half_w_hi;
    float inv_hw = p.inv_half_w_hi;
    float beta = p.beta_hi;

    float2 acc = float2(0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb; ++s0) {
        uint bin = nufft_neighbor_bin(b_m, p.nb0, s0);
        uint start = bin_offsets[bin];
        uint end = bin_offsets[bin + 1u];

        for (uint idx = start; idx < end; ++idx) {
            float d = nufft_wrap_diff_f32(m_f, u0_sorted[idx], nf_f, half_nf);
            if (metal::fabs(d) < hw) {
                float w = nufft_es_weight_f32(d, inv_hw, beta);
                acc += c_sorted[idx] * w;
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_spread_1d_indexed_f32(
    device const float* u0_sorted [[buffer(0)]],
    device const float2* strengths [[buffer(1)]],
    device const uint* perm [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float2* fine_grid [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.nf0) {
        return;
    }

    uint b_m = metal::min(gid / p.bin_size0, p.nb0 - 1u);
    uint n_nb = metal::min(p.nb0, 3u);
    float m_f = float(gid);
    float nf_f = float(p.nf0);
    float half_nf = 0.5f * nf_f;
    float hw = p.half_w_hi;
    float inv_hw = p.inv_half_w_hi;
    float beta = p.beta_hi;

    float2 acc = float2(0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb; ++s0) {
        uint bin = nufft_neighbor_bin(b_m, p.nb0, s0);
        uint start = bin_offsets[bin];
        uint end = bin_offsets[bin + 1u];

        for (uint idx = start; idx < end; ++idx) {
            float d = nufft_wrap_diff_f32(m_f, u0_sorted[idx], nf_f, half_nf);
            if (metal::fabs(d) < hw) {
                float w = nufft_es_weight_f32(d, inv_hw, beta);
                acc += strengths[perm[idx]] * w;
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_deconv_extract_1d_f32(
    device const float2* fine_grid [[buffer(0)]],
    device float2* modes_out [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n0) {
        return;
    }

    uint m = nufft_mode_to_grid(gid, p.n0, p.nf0);
    modes_out[gid] = fine_grid[m] * deconv0[gid];
}

kernel void nufft_deconv_pad_1d_f32(
    device const float2* modes_in [[buffer(0)]],
    device float2* fine_grid [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.nf0) {
        return;
    }

    int idx = nufft_grid_to_mode(gid, p.n0, p.nf0);
    if (idx >= 0) {
        uint ui = uint(idx);
        fine_grid[gid] = modes_in[ui] * deconv0[ui];
    } else {
        fine_grid[gid] = float2(0.0f, 0.0f);
    }
}

kernel void nufft_interp_1d_f32(
    device const float* u0 [[buffer(0)]],
    device const float2* fine_grid [[buffer(1)]],
    device float2* out [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float u = u0[gid];
    int i0 = int(metal::ceil(u - p.half_w_hi));
    uint m = nufft_wrap_start(i0, p.nf0);
    float2 acc = float2(0.0f, 0.0f);

    for (uint r = 0u; r < p.kernel_width; ++r) {
        float s = float(i0 + int(r)) - u;
        float w = nufft_es_weight_f32(s, p.inv_half_w_hi, p.beta_hi);
        acc += fine_grid[m] * w;
        m += 1u;
        if (m == p.nf0) {
            m = 0u;
        }
    }

    out[gid] = acc;
}

// ============================================================================
// 1D NUFFT Kernels — ~48-bit Double-Single
// ============================================================================

kernel void nufft_spread_1d_ds(
    device const float2* u0_sorted [[buffer(0)]],
    device const float4* c_sorted [[buffer(1)]],
    device const uint* bin_offsets [[buffer(2)]],
    device float4* fine_grid [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.nf0) {
        return;
    }

    uint b_m = metal::min(gid / p.bin_size0, p.nb0 - 1u);
    uint n_nb = metal::min(p.nb0, 3u);
    float m_f = float(gid);
    float2 nf_ds = float2(float(p.nf0), 0.0f);
    float half_nf = 0.5f * float(p.nf0);
    float hw_bound = p.half_w_hi + 1e-4f;
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb; ++s0) {
        uint bin = nufft_neighbor_bin(b_m, p.nb0, s0);
        uint start = bin_offsets[bin];
        uint end = bin_offsets[bin + 1u];

        for (uint idx = start; idx < end; ++idx) {
            float2 d = nufft_wrap_diff_ds(m_f, u0_sorted[idx], nf_ds, half_nf);
            if (metal::fabs(d.x) < hw_bound) {
                float2 w = nufft_es_weight_ds(d, inv_hw, beta);
                if (w.x != 0.0f) {
                    acc = cds_add(acc, cds_scale(c_sorted[idx], w));
                }
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_spread_1d_indexed_ds(
    device const float2* u0_sorted [[buffer(0)]],
    device const float4* strengths [[buffer(1)]],
    device const uint* perm [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float4* fine_grid [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.nf0) {
        return;
    }

    uint b_m = metal::min(gid / p.bin_size0, p.nb0 - 1u);
    uint n_nb = metal::min(p.nb0, 3u);
    float m_f = float(gid);
    float2 nf_ds = float2(float(p.nf0), 0.0f);
    float half_nf = 0.5f * float(p.nf0);
    float hw_bound = p.half_w_hi + 1e-4f;
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb; ++s0) {
        uint bin = nufft_neighbor_bin(b_m, p.nb0, s0);
        uint start = bin_offsets[bin];
        uint end = bin_offsets[bin + 1u];

        for (uint idx = start; idx < end; ++idx) {
            float2 d = nufft_wrap_diff_ds(m_f, u0_sorted[idx], nf_ds, half_nf);
            if (metal::fabs(d.x) < hw_bound) {
                float2 w = nufft_es_weight_ds(d, inv_hw, beta);
                if (w.x != 0.0f) {
                    acc = cds_add(acc, cds_scale(strengths[perm[idx]], w));
                }
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_deconv_extract_1d_ds(
    device const float4* fine_grid [[buffer(0)]],
    device float4* modes_out [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n0) {
        return;
    }

    uint m = nufft_mode_to_grid(gid, p.n0, p.nf0);
    modes_out[gid] = cds_scale(fine_grid[m], deconv0[gid]);
}

kernel void nufft_deconv_pad_1d_ds(
    device const float4* modes_in [[buffer(0)]],
    device float4* fine_grid [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.nf0) {
        return;
    }

    int idx = nufft_grid_to_mode(gid, p.n0, p.nf0);
    if (idx >= 0) {
        uint ui = uint(idx);
        fine_grid[gid] = cds_scale(modes_in[ui], deconv0[ui]);
    } else {
        fine_grid[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

kernel void nufft_interp_1d_ds(
    device const float2* u0 [[buffer(0)]],
    device const float4* fine_grid [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float2 u = u0[gid];
    float2 half_w = float2(p.half_w_hi, p.half_w_lo);
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    int i0 = nufft_ds_ceil_to_int(ds_sub(u, half_w));
    uint m = nufft_wrap_start(i0, p.nf0);
    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint r = 0u; r < p.kernel_width; ++r) {
        float2 s = ds_sub(float2(float(i0 + int(r)), 0.0f), u);
        float2 w = nufft_es_weight_ds(s, inv_hw, beta);
        if (w.x != 0.0f) {
            acc = cds_add(acc, cds_scale(fine_grid[m], w));
        }

        m += 1u;
        if (m == p.nf0) {
            m = 0u;
        }
    }

    out[gid] = acc;
}

// ============================================================================
// 2D NUFFT Kernels — FP32
// ============================================================================

kernel void nufft_spread_2d_f32(
    device const float* u0_sorted [[buffer(0)]],
    device const float* u1_sorted [[buffer(1)]],
    device const float2* c_sorted [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float2* fine_grid [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.nf0 * p.nf1;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / p.nf1;
    uint m1 = gid - m0 * p.nf1;

    uint b0 = metal::min(m0 / p.bin_size0, p.nb0 - 1u);
    uint b1 = metal::min(m1 / p.bin_size1, p.nb1 - 1u);
    uint n_nb0 = metal::min(p.nb0, 3u);
    uint n_nb1 = metal::min(p.nb1, 3u);

    float m0_f = float(m0);
    float m1_f = float(m1);
    float nf0_f = float(p.nf0);
    float nf1_f = float(p.nf1);
    float half_nf0 = 0.5f * nf0_f;
    float half_nf1 = 0.5f * nf1_f;
    float hw = p.half_w_hi;
    float inv_hw = p.inv_half_w_hi;
    float beta = p.beta_hi;

    float2 acc = float2(0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb0; ++s0) {
        uint nb0_idx = nufft_neighbor_bin(b0, p.nb0, s0);
        uint row_bin_base = nb0_idx * p.nb1;

        for (uint s1 = 0u; s1 < n_nb1; ++s1) {
            uint bin = row_bin_base + nufft_neighbor_bin(b1, p.nb1, s1);
            uint start = bin_offsets[bin];
            uint end = bin_offsets[bin + 1u];

            for (uint idx = start; idx < end; ++idx) {
                float d0 = nufft_wrap_diff_f32(m0_f, u0_sorted[idx], nf0_f, half_nf0);
                if (metal::fabs(d0) >= hw) {
                    continue;
                }

                float d1 = nufft_wrap_diff_f32(m1_f, u1_sorted[idx], nf1_f, half_nf1);
                if (metal::fabs(d1) >= hw) {
                    continue;
                }

                float w0 = nufft_es_weight_f32(d0, inv_hw, beta);
                float w1 = nufft_es_weight_f32(d1, inv_hw, beta);
                acc += c_sorted[idx] * (w0 * w1);
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_deconv_extract_2d_f32(
    device const float2* fine_grid [[buffer(0)]],
    device float2* modes_out [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    device const float* deconv1 [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n0 * p.n1;
    if (gid >= total) {
        return;
    }

    uint i0 = gid / p.n1;
    uint i1 = gid - i0 * p.n1;
    uint m0 = nufft_mode_to_grid(i0, p.n0, p.nf0);
    uint m1 = nufft_mode_to_grid(i1, p.n1, p.nf1);

    modes_out[gid] = fine_grid[m0 * p.nf1 + m1] * (deconv0[i0] * deconv1[i1]);
}

kernel void nufft_deconv_pad_2d_f32(
    device const float2* modes_in [[buffer(0)]],
    device float2* fine_grid [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    device const float* deconv1 [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.nf0 * p.nf1;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / p.nf1;
    uint m1 = gid - m0 * p.nf1;
    int i0 = nufft_grid_to_mode(m0, p.n0, p.nf0);
    int i1 = nufft_grid_to_mode(m1, p.n1, p.nf1);

    if (i0 >= 0 && i1 >= 0) {
        uint u0 = uint(i0);
        uint u1 = uint(i1);
        fine_grid[gid] = modes_in[u0 * p.n1 + u1] * (deconv0[u0] * deconv1[u1]);
    } else {
        fine_grid[gid] = float2(0.0f, 0.0f);
    }
}

kernel void nufft_interp_2d_f32(
    device const float* u0 [[buffer(0)]],
    device const float* u1 [[buffer(1)]],
    device const float2* fine_grid [[buffer(2)]],
    device float2* out [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float x0 = u0[gid];
    float x1 = u1[gid];
    uint w = p.kernel_width;

    int i0 = int(metal::ceil(x0 - p.half_w_hi));
    int i1 = int(metal::ceil(x1 - p.half_w_hi));
    uint start0 = nufft_wrap_start(i0, p.nf0);
    uint start1 = nufft_wrap_start(i1, p.nf1);

    float wt0[20];
    float wt1[20];

    for (uint r = 0u; r < w; ++r) {
        wt0[r] = nufft_es_weight_f32(float(i0 + int(r)) - x0, p.inv_half_w_hi, p.beta_hi);
        wt1[r] = nufft_es_weight_f32(float(i1 + int(r)) - x1, p.inv_half_w_hi, p.beta_hi);
    }

    float2 acc = float2(0.0f, 0.0f);
    uint m0 = start0;

    for (uint r0 = 0u; r0 < w; ++r0) {
        float w0 = wt0[r0];
        if (w0 != 0.0f) {
            uint row_base = m0 * p.nf1;
            float2 row_acc = float2(0.0f, 0.0f);
            uint m1 = start1;

            for (uint r1 = 0u; r1 < w; ++r1) {
                row_acc += fine_grid[row_base + m1] * wt1[r1];
                m1 += 1u;
                if (m1 == p.nf1) {
                    m1 = 0u;
                }
            }

            acc += row_acc * w0;
        }

        m0 += 1u;
        if (m0 == p.nf0) {
            m0 = 0u;
        }
    }

    out[gid] = acc;
}

// ============================================================================
// 2D NUFFT Kernels — ~48-bit Double-Single
// ============================================================================

kernel void nufft_spread_2d_ds(
    device const float2* u0_sorted [[buffer(0)]],
    device const float2* u1_sorted [[buffer(1)]],
    device const float4* c_sorted [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float4* fine_grid [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.nf0 * p.nf1;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / p.nf1;
    uint m1 = gid - m0 * p.nf1;

    uint b0 = metal::min(m0 / p.bin_size0, p.nb0 - 1u);
    uint b1 = metal::min(m1 / p.bin_size1, p.nb1 - 1u);
    uint n_nb0 = metal::min(p.nb0, 3u);
    uint n_nb1 = metal::min(p.nb1, 3u);

    float m0_f = float(m0);
    float m1_f = float(m1);
    float2 nf0_ds = float2(float(p.nf0), 0.0f);
    float2 nf1_ds = float2(float(p.nf1), 0.0f);
    float half_nf0 = 0.5f * float(p.nf0);
    float half_nf1 = 0.5f * float(p.nf1);
    float hw_bound = p.half_w_hi + 1e-4f;
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb0; ++s0) {
        uint nb0_idx = nufft_neighbor_bin(b0, p.nb0, s0);
        uint row_bin_base = nb0_idx * p.nb1;

        for (uint s1 = 0u; s1 < n_nb1; ++s1) {
            uint bin = row_bin_base + nufft_neighbor_bin(b1, p.nb1, s1);
            uint start = bin_offsets[bin];
            uint end = bin_offsets[bin + 1u];

            for (uint idx = start; idx < end; ++idx) {
                float2 d0 = nufft_wrap_diff_ds(m0_f, u0_sorted[idx], nf0_ds, half_nf0);
                if (metal::fabs(d0.x) >= hw_bound) {
                    continue;
                }

                float2 d1 = nufft_wrap_diff_ds(m1_f, u1_sorted[idx], nf1_ds, half_nf1);
                if (metal::fabs(d1.x) >= hw_bound) {
                    continue;
                }

                float2 w0 = nufft_es_weight_ds(d0, inv_hw, beta);
                if (w0.x == 0.0f) {
                    continue;
                }

                float2 w1 = nufft_es_weight_ds(d1, inv_hw, beta);
                if (w1.x == 0.0f) {
                    continue;
                }

                acc = cds_add(acc, cds_scale(c_sorted[idx], ds_mul(w0, w1)));
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_deconv_extract_2d_ds(
    device const float4* fine_grid [[buffer(0)]],
    device float4* modes_out [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    device const float2* deconv1 [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.n0 * p.n1;
    if (gid >= total) {
        return;
    }

    uint i0 = gid / p.n1;
    uint i1 = gid - i0 * p.n1;
    uint m0 = nufft_mode_to_grid(i0, p.n0, p.nf0);
    uint m1 = nufft_mode_to_grid(i1, p.n1, p.nf1);

    modes_out[gid] = cds_scale(fine_grid[m0 * p.nf1 + m1], ds_mul(deconv0[i0], deconv1[i1]));
}

kernel void nufft_deconv_pad_2d_ds(
    device const float4* modes_in [[buffer(0)]],
    device float4* fine_grid [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    device const float2* deconv1 [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.nf0 * p.nf1;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / p.nf1;
    uint m1 = gid - m0 * p.nf1;
    int i0 = nufft_grid_to_mode(m0, p.n0, p.nf0);
    int i1 = nufft_grid_to_mode(m1, p.n1, p.nf1);

    if (i0 >= 0 && i1 >= 0) {
        uint u0 = uint(i0);
        uint u1 = uint(i1);
        fine_grid[gid] = cds_scale(modes_in[u0 * p.n1 + u1], ds_mul(deconv0[u0], deconv1[u1]));
    } else {
        fine_grid[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

kernel void nufft_interp_2d_ds(
    device const float2* u0 [[buffer(0)]],
    device const float2* u1 [[buffer(1)]],
    device const float4* fine_grid [[buffer(2)]],
    device float4* out [[buffer(3)]],
    constant NufftParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float2 x0 = u0[gid];
    float2 x1 = u1[gid];
    uint w = p.kernel_width;
    float2 half_w = float2(p.half_w_hi, p.half_w_lo);
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    int i0 = nufft_ds_ceil_to_int(ds_sub(x0, half_w));
    int i1 = nufft_ds_ceil_to_int(ds_sub(x1, half_w));
    uint start0 = nufft_wrap_start(i0, p.nf0);
    uint start1 = nufft_wrap_start(i1, p.nf1);

    float2 wt0[20];
    float2 wt1[20];

    for (uint r = 0u; r < w; ++r) {
        wt0[r] = nufft_es_weight_ds(ds_sub(float2(float(i0 + int(r)), 0.0f), x0), inv_hw, beta);
        wt1[r] = nufft_es_weight_ds(ds_sub(float2(float(i1 + int(r)), 0.0f), x1), inv_hw, beta);
    }

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint m0 = start0;

    for (uint r0 = 0u; r0 < w; ++r0) {
        float2 w0 = wt0[r0];
        if (w0.x != 0.0f) {
            uint row_base = m0 * p.nf1;
            float4 row_acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint m1 = start1;

            for (uint r1 = 0u; r1 < w; ++r1) {
                float2 w1 = wt1[r1];
                if (w1.x != 0.0f) {
                    row_acc = cds_add(row_acc, cds_scale(fine_grid[row_base + m1], w1));
                }

                m1 += 1u;
                if (m1 == p.nf1) {
                    m1 = 0u;
                }
            }

            acc = cds_add(acc, cds_scale(row_acc, w0));
        }

        m0 += 1u;
        if (m0 == p.nf0) {
            m0 = 0u;
        }
    }

    out[gid] = acc;
}

// ============================================================================
// 3D NUFFT Kernels — FP32
// ============================================================================

kernel void nufft_spread_3d_f32(
    device const float* u0_sorted [[buffer(0)]],
    device const float* u1_sorted [[buffer(1)]],
    device const float* u2_sorted [[buffer(2)]],
    device const float2* c_sorted [[buffer(3)]],
    device const uint* bin_offsets [[buffer(4)]],
    device float2* fine_grid [[buffer(5)]],
    constant NufftParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint plane = p.nf1 * p.nf2;
    uint total = p.nf0 * plane;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / plane;
    uint rem = gid - m0 * plane;
    uint m1 = rem / p.nf2;
    uint m2 = rem - m1 * p.nf2;

    uint b0 = metal::min(m0 / p.bin_size0, p.nb0 - 1u);
    uint b1 = metal::min(m1 / p.bin_size1, p.nb1 - 1u);
    uint b2 = metal::min(m2 / p.bin_size2, p.nb2 - 1u);
    uint n_nb0 = metal::min(p.nb0, 3u);
    uint n_nb1 = metal::min(p.nb1, 3u);
    uint n_nb2 = metal::min(p.nb2, 3u);

    float m0_f = float(m0);
    float m1_f = float(m1);
    float m2_f = float(m2);
    float nf0_f = float(p.nf0);
    float nf1_f = float(p.nf1);
    float nf2_f = float(p.nf2);
    float half_nf0 = 0.5f * nf0_f;
    float half_nf1 = 0.5f * nf1_f;
    float half_nf2 = 0.5f * nf2_f;
    float hw = p.half_w_hi;
    float inv_hw = p.inv_half_w_hi;
    float beta = p.beta_hi;

    float2 acc = float2(0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb0; ++s0) {
        uint bin0 = nufft_neighbor_bin(b0, p.nb0, s0);
        uint base0 = bin0 * p.nb1;

        for (uint s1 = 0u; s1 < n_nb1; ++s1) {
            uint bin1 = nufft_neighbor_bin(b1, p.nb1, s1);
            uint base1 = (base0 + bin1) * p.nb2;

            for (uint s2 = 0u; s2 < n_nb2; ++s2) {
                uint bin = base1 + nufft_neighbor_bin(b2, p.nb2, s2);
                uint start = bin_offsets[bin];
                uint end = bin_offsets[bin + 1u];

                for (uint idx = start; idx < end; ++idx) {
                    float d0 = nufft_wrap_diff_f32(m0_f, u0_sorted[idx], nf0_f, half_nf0);
                    if (metal::fabs(d0) >= hw) {
                        continue;
                    }

                    float d1 = nufft_wrap_diff_f32(m1_f, u1_sorted[idx], nf1_f, half_nf1);
                    if (metal::fabs(d1) >= hw) {
                        continue;
                    }

                    float d2 = nufft_wrap_diff_f32(m2_f, u2_sorted[idx], nf2_f, half_nf2);
                    if (metal::fabs(d2) >= hw) {
                        continue;
                    }

                    float w0 = nufft_es_weight_f32(d0, inv_hw, beta);
                    float w1 = nufft_es_weight_f32(d1, inv_hw, beta);
                    float w2 = nufft_es_weight_f32(d2, inv_hw, beta);
                    acc += c_sorted[idx] * (w0 * w1 * w2);
                }
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_deconv_extract_3d_f32(
    device const float2* fine_grid [[buffer(0)]],
    device float2* modes_out [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    device const float* deconv1 [[buffer(3)]],
    device const float* deconv2 [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint mode_plane = p.n1 * p.n2;
    uint total = p.n0 * mode_plane;
    if (gid >= total) {
        return;
    }

    uint i0 = gid / mode_plane;
    uint rem = gid - i0 * mode_plane;
    uint i1 = rem / p.n2;
    uint i2 = rem - i1 * p.n2;

    uint m0 = nufft_mode_to_grid(i0, p.n0, p.nf0);
    uint m1 = nufft_mode_to_grid(i1, p.n1, p.nf1);
    uint m2 = nufft_mode_to_grid(i2, p.n2, p.nf2);

    float d = deconv0[i0] * deconv1[i1] * deconv2[i2];
    modes_out[gid] = fine_grid[(m0 * p.nf1 + m1) * p.nf2 + m2] * d;
}

kernel void nufft_deconv_pad_3d_f32(
    device const float2* modes_in [[buffer(0)]],
    device float2* fine_grid [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    device const float* deconv1 [[buffer(3)]],
    device const float* deconv2 [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint plane = p.nf1 * p.nf2;
    uint total = p.nf0 * plane;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / plane;
    uint rem = gid - m0 * plane;
    uint m1 = rem / p.nf2;
    uint m2 = rem - m1 * p.nf2;

    int i0 = nufft_grid_to_mode(m0, p.n0, p.nf0);
    int i1 = nufft_grid_to_mode(m1, p.n1, p.nf1);
    int i2 = nufft_grid_to_mode(m2, p.n2, p.nf2);

    if (i0 >= 0 && i1 >= 0 && i2 >= 0) {
        uint u0 = uint(i0);
        uint u1 = uint(i1);
        uint u2 = uint(i2);
        float d = deconv0[u0] * deconv1[u1] * deconv2[u2];
        fine_grid[gid] = modes_in[(u0 * p.n1 + u1) * p.n2 + u2] * d;
    } else {
        fine_grid[gid] = float2(0.0f, 0.0f);
    }
}

kernel void nufft_interp_3d_f32(
    device const float* u0 [[buffer(0)]],
    device const float* u1 [[buffer(1)]],
    device const float* u2 [[buffer(2)]],
    device const float2* fine_grid [[buffer(3)]],
    device float2* out [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float x0 = u0[gid];
    float x1 = u1[gid];
    float x2 = u2[gid];
    uint w = p.kernel_width;

    int i0 = int(metal::ceil(x0 - p.half_w_hi));
    int i1 = int(metal::ceil(x1 - p.half_w_hi));
    int i2 = int(metal::ceil(x2 - p.half_w_hi));
    uint start0 = nufft_wrap_start(i0, p.nf0);
    uint start1 = nufft_wrap_start(i1, p.nf1);
    uint start2 = nufft_wrap_start(i2, p.nf2);

    float wt0[20];
    float wt1[20];
    float wt2[20];

    for (uint r = 0u; r < w; ++r) {
        wt0[r] = nufft_es_weight_f32(float(i0 + int(r)) - x0, p.inv_half_w_hi, p.beta_hi);
        wt1[r] = nufft_es_weight_f32(float(i1 + int(r)) - x1, p.inv_half_w_hi, p.beta_hi);
        wt2[r] = nufft_es_weight_f32(float(i2 + int(r)) - x2, p.inv_half_w_hi, p.beta_hi);
    }

    uint plane = p.nf1 * p.nf2;
    float2 acc = float2(0.0f, 0.0f);
    uint m0 = start0;

    for (uint r0 = 0u; r0 < w; ++r0) {
        float w0 = wt0[r0];
        if (w0 != 0.0f) {
            uint plane_base = m0 * plane;
            float2 plane_acc = float2(0.0f, 0.0f);
            uint m1 = start1;

            for (uint r1 = 0u; r1 < w; ++r1) {
                float w1 = wt1[r1];
                if (w1 != 0.0f) {
                    uint row_base = plane_base + m1 * p.nf2;
                    float2 row_acc = float2(0.0f, 0.0f);
                    uint m2 = start2;

                    for (uint r2 = 0u; r2 < w; ++r2) {
                        row_acc += fine_grid[row_base + m2] * wt2[r2];
                        m2 += 1u;
                        if (m2 == p.nf2) {
                            m2 = 0u;
                        }
                    }

                    plane_acc += row_acc * w1;
                }

                m1 += 1u;
                if (m1 == p.nf1) {
                    m1 = 0u;
                }
            }

            acc += plane_acc * w0;
        }

        m0 += 1u;
        if (m0 == p.nf0) {
            m0 = 0u;
        }
    }

    out[gid] = acc;
}

// ============================================================================
// 3D NUFFT Kernels — ~48-bit Double-Single
// ============================================================================

kernel void nufft_spread_3d_ds(
    device const float2* u0_sorted [[buffer(0)]],
    device const float2* u1_sorted [[buffer(1)]],
    device const float2* u2_sorted [[buffer(2)]],
    device const float4* c_sorted [[buffer(3)]],
    device const uint* bin_offsets [[buffer(4)]],
    device float4* fine_grid [[buffer(5)]],
    constant NufftParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint plane = p.nf1 * p.nf2;
    uint total = p.nf0 * plane;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / plane;
    uint rem = gid - m0 * plane;
    uint m1 = rem / p.nf2;
    uint m2 = rem - m1 * p.nf2;

    uint b0 = metal::min(m0 / p.bin_size0, p.nb0 - 1u);
    uint b1 = metal::min(m1 / p.bin_size1, p.nb1 - 1u);
    uint b2 = metal::min(m2 / p.bin_size2, p.nb2 - 1u);
    uint n_nb0 = metal::min(p.nb0, 3u);
    uint n_nb1 = metal::min(p.nb1, 3u);
    uint n_nb2 = metal::min(p.nb2, 3u);

    float m0_f = float(m0);
    float m1_f = float(m1);
    float m2_f = float(m2);
    float2 nf0_ds = float2(float(p.nf0), 0.0f);
    float2 nf1_ds = float2(float(p.nf1), 0.0f);
    float2 nf2_ds = float2(float(p.nf2), 0.0f);
    float half_nf0 = 0.5f * float(p.nf0);
    float half_nf1 = 0.5f * float(p.nf1);
    float half_nf2 = 0.5f * float(p.nf2);
    float hw_bound = p.half_w_hi + 1e-4f;
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint s0 = 0u; s0 < n_nb0; ++s0) {
        uint bin0 = nufft_neighbor_bin(b0, p.nb0, s0);
        uint base0 = bin0 * p.nb1;

        for (uint s1 = 0u; s1 < n_nb1; ++s1) {
            uint bin1 = nufft_neighbor_bin(b1, p.nb1, s1);
            uint base1 = (base0 + bin1) * p.nb2;

            for (uint s2 = 0u; s2 < n_nb2; ++s2) {
                uint bin = base1 + nufft_neighbor_bin(b2, p.nb2, s2);
                uint start = bin_offsets[bin];
                uint end = bin_offsets[bin + 1u];

                for (uint idx = start; idx < end; ++idx) {
                    float2 d0 = nufft_wrap_diff_ds(m0_f, u0_sorted[idx], nf0_ds, half_nf0);
                    if (metal::fabs(d0.x) >= hw_bound) {
                        continue;
                    }

                    float2 d1 = nufft_wrap_diff_ds(m1_f, u1_sorted[idx], nf1_ds, half_nf1);
                    if (metal::fabs(d1.x) >= hw_bound) {
                        continue;
                    }

                    float2 d2 = nufft_wrap_diff_ds(m2_f, u2_sorted[idx], nf2_ds, half_nf2);
                    if (metal::fabs(d2.x) >= hw_bound) {
                        continue;
                    }

                    float2 w0 = nufft_es_weight_ds(d0, inv_hw, beta);
                    if (w0.x == 0.0f) {
                        continue;
                    }

                    float2 w1 = nufft_es_weight_ds(d1, inv_hw, beta);
                    if (w1.x == 0.0f) {
                        continue;
                    }

                    float2 w2 = nufft_es_weight_ds(d2, inv_hw, beta);
                    if (w2.x == 0.0f) {
                        continue;
                    }

                    float2 w = ds_mul(ds_mul(w0, w1), w2);
                    acc = cds_add(acc, cds_scale(c_sorted[idx], w));
                }
            }
        }
    }

    fine_grid[gid] = acc;
}

kernel void nufft_deconv_extract_3d_ds(
    device const float4* fine_grid [[buffer(0)]],
    device float4* modes_out [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    device const float2* deconv1 [[buffer(3)]],
    device const float2* deconv2 [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint mode_plane = p.n1 * p.n2;
    uint total = p.n0 * mode_plane;
    if (gid >= total) {
        return;
    }

    uint i0 = gid / mode_plane;
    uint rem = gid - i0 * mode_plane;
    uint i1 = rem / p.n2;
    uint i2 = rem - i1 * p.n2;

    uint m0 = nufft_mode_to_grid(i0, p.n0, p.nf0);
    uint m1 = nufft_mode_to_grid(i1, p.n1, p.nf1);
    uint m2 = nufft_mode_to_grid(i2, p.n2, p.nf2);

    float2 d = ds_mul(ds_mul(deconv0[i0], deconv1[i1]), deconv2[i2]);
    modes_out[gid] = cds_scale(fine_grid[(m0 * p.nf1 + m1) * p.nf2 + m2], d);
}

kernel void nufft_deconv_pad_3d_ds(
    device const float4* modes_in [[buffer(0)]],
    device float4* fine_grid [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    device const float2* deconv1 [[buffer(3)]],
    device const float2* deconv2 [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint plane = p.nf1 * p.nf2;
    uint total = p.nf0 * plane;
    if (gid >= total) {
        return;
    }

    uint m0 = gid / plane;
    uint rem = gid - m0 * plane;
    uint m1 = rem / p.nf2;
    uint m2 = rem - m1 * p.nf2;

    int i0 = nufft_grid_to_mode(m0, p.n0, p.nf0);
    int i1 = nufft_grid_to_mode(m1, p.n1, p.nf1);
    int i2 = nufft_grid_to_mode(m2, p.n2, p.nf2);

    if (i0 >= 0 && i1 >= 0 && i2 >= 0) {
        uint u0 = uint(i0);
        uint u1 = uint(i1);
        uint u2 = uint(i2);
        float2 d = ds_mul(ds_mul(deconv0[u0], deconv1[u1]), deconv2[u2]);
        fine_grid[gid] = cds_scale(modes_in[(u0 * p.n1 + u1) * p.n2 + u2], d);
    } else {
        fine_grid[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

kernel void nufft_interp_3d_ds(
    device const float2* u0 [[buffer(0)]],
    device const float2* u1 [[buffer(1)]],
    device const float2* u2 [[buffer(2)]],
    device const float4* fine_grid [[buffer(3)]],
    device float4* out [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float2 x0 = u0[gid];
    float2 x1 = u1[gid];
    float2 x2 = u2[gid];
    uint w = p.kernel_width;
    float2 half_w = float2(p.half_w_hi, p.half_w_lo);
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    int i0 = nufft_ds_ceil_to_int(ds_sub(x0, half_w));
    int i1 = nufft_ds_ceil_to_int(ds_sub(x1, half_w));
    int i2 = nufft_ds_ceil_to_int(ds_sub(x2, half_w));
    uint start0 = nufft_wrap_start(i0, p.nf0);
    uint start1 = nufft_wrap_start(i1, p.nf1);
    uint start2 = nufft_wrap_start(i2, p.nf2);

    float2 wt0[20];
    float2 wt1[20];
    float2 wt2[20];

    for (uint r = 0u; r < w; ++r) {
        wt0[r] = nufft_es_weight_ds(ds_sub(float2(float(i0 + int(r)), 0.0f), x0), inv_hw, beta);
        wt1[r] = nufft_es_weight_ds(ds_sub(float2(float(i1 + int(r)), 0.0f), x1), inv_hw, beta);
        wt2[r] = nufft_es_weight_ds(ds_sub(float2(float(i2 + int(r)), 0.0f), x2), inv_hw, beta);
    }

    uint plane = p.nf1 * p.nf2;
    float4 acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint m0 = start0;

    for (uint r0 = 0u; r0 < w; ++r0) {
        float2 w0 = wt0[r0];
        if (w0.x != 0.0f) {
            uint plane_base = m0 * plane;
            float4 plane_acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint m1 = start1;

            for (uint r1 = 0u; r1 < w; ++r1) {
                float2 w1 = wt1[r1];
                if (w1.x != 0.0f) {
                    uint row_base = plane_base + m1 * p.nf2;
                    float4 row_acc = float4(0.0f, 0.0f, 0.0f, 0.0f);
                    uint m2 = start2;

                    for (uint r2 = 0u; r2 < w; ++r2) {
                        float2 w2 = wt2[r2];
                        if (w2.x != 0.0f) {
                            row_acc = cds_add(row_acc, cds_scale(fine_grid[row_base + m2], w2));
                        }

                        m2 += 1u;
                        if (m2 == p.nf2) {
                            m2 = 0u;
                        }
                    }

                    plane_acc = cds_add(plane_acc, cds_scale(row_acc, w1));
                }

                m1 += 1u;
                if (m1 == p.nf1) {
                    m1 = 0u;
                }
            }

            acc = cds_add(acc, cds_scale(plane_acc, w0));
        }

        m0 += 1u;
        if (m0 == p.nf0) {
            m0 = 0u;
        }
    }

    out[gid] = acc;
}


// ============================================================================
// GPU-Resident 1D NUFFT Coordinate Folding, Histogram, Prefix-Sum & Bucketing
// ============================================================================

inline float nufft_fold_coord_f32(float x, uint nf0, float inv_h) {
    constexpr float TAU_HI = 6.2831854820251465f;
    constexpr float TAU_LO = -1.7484555267617756e-7f;
    constexpr float INV_TAU = 0.15915493667125702f;

    float r;
    if (x >= 0.0f && x < TAU_HI) {
        r = x;
    } else {
        float q = metal::floor(x * INV_TAU);
        r = metal::fma(-q, TAU_HI, x);
        r = metal::fma(-q, TAU_LO, r);
        if (r < 0.0f) {
            r = metal::fma(1.0f, TAU_HI, r) + TAU_LO;
        }
        if (r >= TAU_HI) {
            r = metal::fma(-1.0f, TAU_HI, r) - TAU_LO;
        }
        if (r < 0.0f) {
            r = 0.0f;
        }
    }

    float nf_f = float(nf0);
    float u = r * inv_h;
    if (!(u >= 0.0f && u < nf_f)) {
        u = 0.0f;
    }

    return u;
}

inline float2 nufft_ds_floor(float2 a) {
    float f = metal::floor(a.x);
    if (f == a.x) {
        return fft_ds_add(float2(f, 0.0f), float2(metal::floor(a.y), 0.0f));
    }

    return float2(f, 0.0f);
}

inline float2 nufft_fold_coord_ds(float2 x, uint nf0, float2 inv_h) {
    constexpr float TAU_HI = 6.2831854820251465f;
    constexpr float TAU_LO = -1.7484555267617756e-7f;
    constexpr float TAU_REM = -7.105427357601002e-15f;
    constexpr float INV_TAU_HI = 0.15915493667125702f;
    constexpr float INV_TAU_LO = 6.4206382433e-9f;

    float2 tau_ds = float2(TAU_HI, TAU_LO);
    float2 inv_tau_ds = float2(INV_TAU_HI, INV_TAU_LO);

    float2 r;
    bool in_pos = (x.x > 0.0f || (x.x == 0.0f && x.y >= 0.0f))
        && (x.x < TAU_HI || (x.x == TAU_HI && x.y < TAU_LO));

    if (in_pos) {
        r = x;
    } else {
        float2 q = nufft_ds_floor(fft_ds_mul(x, inv_tau_ds));
        r = fft_ds_sub(x, fft_ds_mul(q, tau_ds));
        r = fft_ds_sub(r, fft_ds_mul_f32(q, TAU_REM));

        if (r.x < 0.0f || (r.x == 0.0f && r.y < 0.0f)) {
            r = fft_ds_add(r, tau_ds);
        }
        if (r.x > TAU_HI || (r.x == TAU_HI && r.y >= TAU_LO)) {
            r = fft_ds_sub(r, tau_ds);
        }
        if (r.x < 0.0f || (r.x == 0.0f && r.y < 0.0f)) {
            r = float2(0.0f, 0.0f);
        }
    }

    float nf_f = float(nf0);
    float2 u = fft_ds_mul(r, inv_h);
    if (!metal::isfinite(u.x) || u.x < 0.0f || (u.x == 0.0f && u.y < 0.0f) || u.x >= nf_f) {
        u = float2(0.0f, 0.0f);
    }

    return u;
}

kernel void nufft_zero_u32(
    device uint* dst [[buffer(0)]],
    constant ZeroFillParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) {
        dst[gid] = 0u;
    }
}

kernel void nufft_scan_blocks(
    device const uint* counts [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device uint* block_sums [[buffer(2)]],
    constant NufftScanParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]
) {
    threadgroup uint tg[256];

    uint base = tgid * 1024u + lid * 4u;
    uint v0 = (base + 0u < p.count) ? counts[base + 0u] : 0u;
    uint v1 = (base + 1u < p.count) ? counts[base + 1u] : 0u;
    uint v2 = (base + 2u < p.count) ? counts[base + 2u] : 0u;
    uint v3 = (base + 3u < p.count) ? counts[base + 3u] : 0u;

    uint s01 = v0 + v1;
    uint s012 = s01 + v2;
    uint s_all = s012 + v3;

    tg[lid] = s_all;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint offset = 1u; offset < 256u; offset <<= 1u) {
        uint idx = (lid + 1u) * (offset << 1u) - 1u;
        if (idx < 256u) {
            tg[idx] += tg[idx - offset];
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        uint total = tg[255];
        tg[255] = 0u;

        if (p.num_blocks > 1u) {
            block_sums[tgid] = total;
        }
        if (p.write_total != 0u && tgid == 0u) {
            offsets[p.count] = total;
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    for (uint offset = 128u; offset > 0u; offset >>= 1u) {
        uint idx = (lid + 1u) * (offset << 1u) - 1u;
        if (idx < 256u) {
            uint t = tg[idx - offset];
            tg[idx - offset] = tg[idx];
            tg[idx] += t;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }

    uint prefix = tg[lid];
    if (base + 0u < p.count) { offsets[base + 0u] = prefix; }
    if (base + 1u < p.count) { offsets[base + 1u] = prefix + v0; }
    if (base + 2u < p.count) { offsets[base + 2u] = prefix + s01; }
    if (base + 3u < p.count) { offsets[base + 3u] = prefix + s012; }
}

kernel void nufft_scan_add_offsets(
    device uint* offsets [[buffer(0)]],
    device const uint* block_offsets [[buffer(1)]],
    constant NufftScanParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) {
        offsets[gid] += block_offsets[gid >> 10u];
    } else if (gid == p.count) {
        offsets[p.count] = block_offsets[p.num_blocks];
    }
}

kernel void nufft_fold_only_1d_f32(
    device const float* x [[buffer(0)]],
    device float* u_folded [[buffer(1)]],
    constant NufftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    u_folded[gid] = nufft_fold_coord_f32(x[gid], p.nf0, p.inv_h_hi);
}

kernel void nufft_fold_only_1d_ds(
    device const float2* x [[buffer(0)]],
    device float2* u_folded [[buffer(1)]],
    constant NufftParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    u_folded[gid] = nufft_fold_coord_ds(x[gid], p.nf0, float2(p.inv_h_hi, p.inv_h_lo));
}

kernel void nufft_fold_histogram_1d_f32(
    device const float* x [[buffer(0)]],
    device float* u_folded [[buffer(1)]],
    device uint* point_bins [[buffer(2)]],
    device uint* point_local_pos [[buffer(3)]],
    device metal::atomic_uint* bin_counts [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float u = nufft_fold_coord_f32(x[gid], p.nf0, p.inv_h_hi);
    uint cell = metal::min(uint(metal::floor(u)), p.nf0 - 1u);
    uint bin = metal::min(cell / p.bin_size0, p.nb0 - 1u);

    u_folded[gid] = u;
    point_bins[gid] = bin;
    point_local_pos[gid] =
        metal::atomic_fetch_add_explicit(&bin_counts[bin], 1u, metal::memory_order_relaxed);
}

kernel void nufft_fold_histogram_1d_ds(
    device const float2* x [[buffer(0)]],
    device float2* u_folded [[buffer(1)]],
    device uint* point_bins [[buffer(2)]],
    device uint* point_local_pos [[buffer(3)]],
    device metal::atomic_uint* bin_counts [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    float2 u = nufft_fold_coord_ds(x[gid], p.nf0, float2(p.inv_h_hi, p.inv_h_lo));
    int cell_i = int(nufft_ds_floor(u).x);
    uint cell = (cell_i <= 0) ? 0u : metal::min(uint(cell_i), p.nf0 - 1u);
    uint bin = metal::min(cell / p.bin_size0, p.nb0 - 1u);

    u_folded[gid] = u;
    point_bins[gid] = bin;
    point_local_pos[gid] =
        metal::atomic_fetch_add_explicit(&bin_counts[bin], 1u, metal::memory_order_relaxed);
}

kernel void nufft_scatter_1d_f32(
    device const float* u_folded [[buffer(0)]],
    device const uint* point_bins [[buffer(1)]],
    device const uint* point_local_pos [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float* u0_sorted [[buffer(4)]],
    device uint* perm [[buffer(5)]],
    constant NufftParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    uint dst = bin_offsets[point_bins[gid]] + point_local_pos[gid];
    u0_sorted[dst] = u_folded[gid];
    perm[dst] = gid;
}

kernel void nufft_scatter_1d_ds(
    device const float2* u_folded [[buffer(0)]],
    device const uint* point_bins [[buffer(1)]],
    device const uint* point_local_pos [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float2* u0_sorted [[buffer(4)]],
    device uint* perm [[buffer(5)]],
    constant NufftParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_points) {
        return;
    }

    uint dst = bin_offsets[point_bins[gid]] + point_local_pos[gid];
    u0_sorted[dst] = u_folded[gid];
    perm[dst] = gid;
}

// ============================================================================
// Batched Multi-Channel 1D NUFFT Kernels (Shared Buckets & ES Weights)
// ============================================================================

kernel void nufft_spread_1d_batched_f32(
    device const float* u0_sorted [[buffer(0)]],
    device const float2* strengths [[buffer(1)]],
    device const uint* perm [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float2* fine_grid [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint num_tiles = (p.batch + 7u) >> 3u;
    uint tile = gid / p.nf0;
    if (tile >= num_tiles) {
        return;
    }

    uint m = gid - tile * p.nf0;
    uint b0 = tile << 3u;
    uint tile_ch = metal::min(8u, p.batch - b0);

    uint b_m = metal::min(m / p.bin_size0, p.nb0 - 1u);
    uint n_nb = metal::min(p.nb0, 3u);
    float m_f = float(m);
    float nf_f = float(p.nf0);
    float half_nf = 0.5f * nf_f;
    float hw = p.half_w_hi;
    float inv_hw = p.inv_half_w_hi;
    float beta = p.beta_hi;

    float2 acc[8];
    for (uint t = 0u; t < 8u; ++t) {
        acc[t] = float2(0.0f, 0.0f);
    }

    for (uint s0 = 0u; s0 < n_nb; ++s0) {
        uint bin = nufft_neighbor_bin(b_m, p.nb0, s0);
        uint start = bin_offsets[bin];
        uint end = bin_offsets[bin + 1u];

        for (uint idx = start; idx < end; ++idx) {
            float d = nufft_wrap_diff_f32(m_f, u0_sorted[idx], nf_f, half_nf);
            if (metal::fabs(d) < hw) {
                float w = nufft_es_weight_f32(d, inv_hw, beta);
                uint p_idx = perm[idx];

                for (uint t = 0u; t < tile_ch; ++t) {
                    acc[t] += strengths[(b0 + t) * p.num_points + p_idx] * w;
                }
            }
        }
    }

    for (uint t = 0u; t < tile_ch; ++t) {
        fine_grid[(b0 + t) * p.nf0 + m] = acc[t];
    }
}

kernel void nufft_spread_1d_batched_ds(
    device const float2* u0_sorted [[buffer(0)]],
    device const float4* strengths [[buffer(1)]],
    device const uint* perm [[buffer(2)]],
    device const uint* bin_offsets [[buffer(3)]],
    device float4* fine_grid [[buffer(4)]],
    constant NufftParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint num_tiles = (p.batch + 3u) >> 2u;
    uint tile = gid / p.nf0;
    if (tile >= num_tiles) {
        return;
    }

    uint m = gid - tile * p.nf0;
    uint b0 = tile << 2u;
    uint tile_ch = metal::min(4u, p.batch - b0);

    uint b_m = metal::min(m / p.bin_size0, p.nb0 - 1u);
    uint n_nb = metal::min(p.nb0, 3u);
    float m_f = float(m);
    float2 nf_ds = float2(float(p.nf0), 0.0f);
    float half_nf = 0.5f * float(p.nf0);
    float hw_bound = p.half_w_hi + 1e-4f;
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    float4 acc[4];
    for (uint t = 0u; t < 4u; ++t) {
        acc[t] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (uint s0 = 0u; s0 < n_nb; ++s0) {
        uint bin = nufft_neighbor_bin(b_m, p.nb0, s0);
        uint start = bin_offsets[bin];
        uint end = bin_offsets[bin + 1u];

        for (uint idx = start; idx < end; ++idx) {
            float2 d = nufft_wrap_diff_ds(m_f, u0_sorted[idx], nf_ds, half_nf);
            if (metal::fabs(d.x) < hw_bound) {
                float2 w = nufft_es_weight_ds(d, inv_hw, beta);
                if (w.x != 0.0f) {
                    uint p_idx = perm[idx];

                    for (uint t = 0u; t < tile_ch; ++t) {
                        acc[t] = cds_add(acc[t], cds_scale(strengths[(b0 + t) * p.num_points + p_idx], w));
                    }
                }
            }
        }
    }

    for (uint t = 0u; t < tile_ch; ++t) {
        fine_grid[(b0 + t) * p.nf0 + m] = acc[t];
    }
}

kernel void nufft_deconv_extract_1d_batched_f32(
    device const float2* fine_grid [[buffer(0)]],
    device float2* modes_out [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.n0;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n0;
    uint k = gid - b * p.n0;
    uint m = nufft_mode_to_grid(k, p.n0, p.nf0);

    modes_out[gid] = fine_grid[b * p.nf0 + m] * deconv0[k];
}

kernel void nufft_deconv_extract_1d_batched_ds(
    device const float4* fine_grid [[buffer(0)]],
    device float4* modes_out [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.n0;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.n0;
    uint k = gid - b * p.n0;
    uint m = nufft_mode_to_grid(k, p.n0, p.nf0);

    modes_out[gid] = cds_scale(fine_grid[b * p.nf0 + m], deconv0[k]);
}

kernel void nufft_deconv_pad_1d_batched_f32(
    device const float2* modes_in [[buffer(0)]],
    device float2* fine_grid [[buffer(1)]],
    device const float* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.nf0;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.nf0;
    uint m = gid - b * p.nf0;
    int idx = nufft_grid_to_mode(m, p.n0, p.nf0);

    if (idx >= 0) {
        uint ui = uint(idx);
        fine_grid[gid] = modes_in[b * p.n0 + ui] * deconv0[ui];
    } else {
        fine_grid[gid] = float2(0.0f, 0.0f);
    }
}

kernel void nufft_deconv_pad_1d_batched_ds(
    device const float4* modes_in [[buffer(0)]],
    device float4* fine_grid [[buffer(1)]],
    device const float2* deconv0 [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.batch * p.nf0;
    if (gid >= total) {
        return;
    }

    uint b = gid / p.nf0;
    uint m = gid - b * p.nf0;
    int idx = nufft_grid_to_mode(m, p.n0, p.nf0);

    if (idx >= 0) {
        uint ui = uint(idx);
        fine_grid[gid] = cds_scale(modes_in[b * p.n0 + ui], deconv0[ui]);
    } else {
        fine_grid[gid] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

kernel void nufft_interp_1d_batched_f32(
    device const float* u0 [[buffer(0)]],
    device const float2* fine_grid [[buffer(1)]],
    device float2* out [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint num_tiles = (p.batch + 7u) >> 3u;
    uint tile = gid / p.num_points;
    if (tile >= num_tiles) {
        return;
    }

    uint j = gid - tile * p.num_points;
    uint b0 = tile << 3u;
    uint tile_ch = metal::min(8u, p.batch - b0);

    float u = u0[j];
    int i0 = int(metal::ceil(u - p.half_w_hi));
    uint m = nufft_wrap_start(i0, p.nf0);

    float2 acc[8];
    for (uint t = 0u; t < 8u; ++t) {
        acc[t] = float2(0.0f, 0.0f);
    }

    for (uint r = 0u; r < p.kernel_width; ++r) {
        float s = float(i0 + int(r)) - u;
        float w = nufft_es_weight_f32(s, p.inv_half_w_hi, p.beta_hi);

        for (uint t = 0u; t < tile_ch; ++t) {
            acc[t] += fine_grid[(b0 + t) * p.nf0 + m] * w;
        }

        m += 1u;
        if (m == p.nf0) {
            m = 0u;
        }
    }

    for (uint t = 0u; t < tile_ch; ++t) {
        out[(b0 + t) * p.num_points + j] = acc[t];
    }
}

kernel void nufft_interp_1d_batched_ds(
    device const float2* u0 [[buffer(0)]],
    device const float4* fine_grid [[buffer(1)]],
    device float4* out [[buffer(2)]],
    constant NufftParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint num_tiles = (p.batch + 3u) >> 2u;
    uint tile = gid / p.num_points;
    if (tile >= num_tiles) {
        return;
    }

    uint j = gid - tile * p.num_points;
    uint b0 = tile << 2u;
    uint tile_ch = metal::min(4u, p.batch - b0);

    float2 u = u0[j];
    float2 half_w = float2(p.half_w_hi, p.half_w_lo);
    float2 inv_hw = float2(p.inv_half_w_hi, p.inv_half_w_lo);
    float2 beta = float2(p.beta_hi, p.beta_lo);

    int i0 = nufft_ds_ceil_to_int(ds_sub(u, half_w));
    uint m = nufft_wrap_start(i0, p.nf0);

    float4 acc[4];
    for (uint t = 0u; t < 4u; ++t) {
        acc[t] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (uint r = 0u; r < p.kernel_width; ++r) {
        float2 s = ds_sub(float2(float(i0 + int(r)), 0.0f), u);
        float2 w = nufft_es_weight_ds(s, inv_hw, beta);
        if (w.x != 0.0f) {
            for (uint t = 0u; t < tile_ch; ++t) {
                acc[t] = cds_add(acc[t], cds_scale(fine_grid[(b0 + t) * p.nf0 + m], w));
            }
        }

        m += 1u;
        if (m == p.nf0) {
            m = 0u;
        }
    }

    for (uint t = 0u; t < tile_ch; ++t) {
        out[(b0 + t) * p.num_points + j] = acc[t];
    }
}
