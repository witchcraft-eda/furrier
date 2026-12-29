// ---- Convolution, STFT/ISTFT Overlap-Add, Welch, Torus Scatter/Gather ----

extern "C" __global__ __launch_bounds__(256) void convolve_pointwise_mul(
    Cplx* data, const Cplx* kernel_spec, PointwiseMulParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.spec_len) { return; }
    unsigned int k = gid % p.spec_len;
    data[gid] = c_mul(data[gid], kernel_spec[k]);
}

extern "C" __global__ __launch_bounds__(256) void convolve_pad_blocks(
    const RealT* signal, RealT* blocks_out, ConvolveBlocksParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.num_blocks * p.fft_len) { return; }
    unsigned int b = gid / p.fft_len;
    unsigned int i = gid - b * p.fft_len;
    if (i < p.block_len) {
        unsigned int sig_idx = b * p.block_len + i;
        blocks_out[gid] = (sig_idx < p.sig_len) ? signal[sig_idx] : r_zero();
    } else {
        blocks_out[gid] = r_zero();
    }
}

extern "C" __global__ __launch_bounds__(256) void convolve_overlap_add(
    const RealT* blocks_in, RealT* out_sig, ConvolveBlocksParams p)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.full_len) { return; }
    unsigned int b_end = i / p.block_len;
    if (b_end >= p.num_blocks) { b_end = p.num_blocks - 1u; }
    unsigned int b_start = (i + 1u > p.fft_len) ? ((i + 1u - p.fft_len + p.block_len - 1u) / p.block_len) : 0u;
    RealT acc = r_zero();
    for (unsigned int b = b_start; b <= b_end; ++b) {
        unsigned int off = i - b * p.block_len;
        if (off < p.fft_len) {
            acc = r_add(acc, blocks_in[b * p.fft_len + off]);
        }
    }
    out_sig[i] = acc;
}

extern "C" __global__ __launch_bounds__(256) void stft_istft_overlap_add(
    const RealT* frames_time, const RealT* window, RealT* out_sig, IstftOverlapParams p)
{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.target_len) { return; }
    unsigned int pos = i + p.pad_left;
    unsigned int f_end = pos / p.hop_len;
    if (f_end >= p.num_frames) { f_end = p.num_frames - 1u; }
    unsigned int f_start = (pos + 1u > p.win_len) ? ((pos + 1u - p.win_len + p.hop_len - 1u) / p.hop_len) : 0u;
    double acc = 0.0;
    double norm = 0.0;
    for (unsigned int f = f_start; f <= f_end; ++f) {
        unsigned int off = pos - f * p.hop_len;
        if (off < p.win_len) {
            double wi = r_to_f64(window[off]);
            double xi = r_to_f64(frames_time[f * p.nfft + off]);
            acc += xi * wi;
            norm += wi * wi;
        }
    }
    out_sig[i] = (norm > 1e-18) ? r_from_f64(acc / norm) : r_zero();
}

extern "C" __global__ __launch_bounds__(256) void psd_accum_real(
    const Cplx* spec, double* psd_out, PsdAccumParams p)
{
    unsigned int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.spec_len) { return; }
    double sum = 0.0;
    for (unsigned int s = 0u; s < p.num_segments; ++s) {
        sum += c_norm2_f64(spec[s * p.spec_len + k]);
    }
    double val = sum * p.scale_f64;
    if (p.one_sided != 0u) {
        bool is_dc = (k == 0u);
        bool is_nyq = ((p.nfft & 1u) == 0u) && (k == p.spec_len - 1u);
        if (!is_dc && !is_nyq) {
            val *= 2.0;
        }
    }
    psd_out[k] = val;
}

extern "C" __global__ __launch_bounds__(256) void window_frame_real(
    const RealT* signal, const RealT* window, RealT* frames_out, WindowFrameParams p)
{
    unsigned int f = blockIdx.x;
    if (f >= p.num_frames) { return; }
    unsigned int tid = threadIdx.x;
    unsigned int tgs = blockDim.x;
    long long base_i = (long long)(f * p.hop_len) - (long long)p.pad_left;

    __shared__ double s_sum_y[256];
    __shared__ double s_sum_iy[256];
    __shared__ double s_mean;
    __shared__ double s_slope;

    if (p.detrend_mode != 0u) {
        // Parallel workgroup reduction across up to 256 threads (zero serial tid==0 stall).
        unsigned int active = (tgs < 256u) ? tgs : 256u;
        if (tid < active) {
            double acc_y = 0.0;
            double acc_iy = 0.0;
            for (unsigned int i = tid; i < p.seg_len; i += active) {
                long long idx = base_i + (long long)i;
                double v = (idx >= 0 && (unsigned long long)idx < (unsigned long long)p.sig_len)
                    ? r_to_f64(signal[(unsigned int)idx])
                    : 0.0;
                acc_y += v;
                acc_iy += (double)i * v;
            }
            s_sum_y[tid] = acc_y;
            s_sum_iy[tid] = acc_iy;
        }
        __syncthreads();

        for (unsigned int stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride && (tid + stride) < active) {
                s_sum_y[tid] += s_sum_y[tid + stride];
                s_sum_iy[tid] += s_sum_iy[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0u) {
            double n_d = (double)p.seg_len;
            double mean = s_sum_y[0] / n_d;
            s_mean = mean;
            if (p.detrend_mode == 2u && p.seg_len > 1u) {
                double xm = 0.5 * (n_d - 1.0);
                double var = n_d * (n_d * n_d - 1.0) / 12.0;
                s_slope = (s_sum_iy[0] - n_d * xm * mean) / var;
            } else {
                s_slope = 0.0;
            }
        }
        __syncthreads();
    }

    double mean = (p.detrend_mode != 0u) ? s_mean : 0.0;
    double slope = (p.detrend_mode == 2u) ? s_slope : 0.0;
    double xm = 0.5 * ((double)p.seg_len - 1.0);
    unsigned int out_base = f * p.nfft;

    for (unsigned int i = tid; i < p.nfft; i += tgs) {
        if (i < p.seg_len) {
            long long idx = base_i + (long long)i;
            RealT sample = (idx >= 0 && (unsigned long long)idx < (unsigned long long)p.sig_len)
                ? signal[(unsigned int)idx]
                : r_zero();
            if (p.detrend_mode != 0u) {
                double trend = mean + slope * ((double)i - xm);
                sample = r_sub(sample, r_from_f64(trend));
            }
            frames_out[out_base + i] = r_mul(sample, window[i]);
        } else {
            frames_out[out_base + i] = r_zero();
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void torus_scatter_dense(
    const Cplx* spec_batch,
    const TorusDenseScatterEntry* dense_map,
    Cplx* half_batch,
    TorusMapParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.batch * p.spec_buf_len;
    if (gid >= total) { return; }
    unsigned int b = gid / p.spec_buf_len;
    unsigned int s = gid - b * p.spec_buf_len;
    TorusDenseScatterEntry e = dense_map[s];
    if (e.mode == 0u) {
        half_batch[gid] = c_make(r_zero(), r_zero());
    } else {
        Cplx v = spec_batch[b * p.num_tones + e.tone_idx];
        if (e.mode == 1u) {
            half_batch[gid] = v;
        } else if (e.mode == 2u) {
            half_batch[gid] = c_conj(v);
        } else {
            half_batch[gid] = c_make(c_re(v), r_zero());
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void torus_gather_tones(
    const Cplx* half_batch,
    const TorusToneMapEntry* map,
    Cplx* spec_out,
    TorusMapParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.num_tones) { return; }
    unsigned int b = gid / p.num_tones;
    unsigned int t = gid - b * p.num_tones;
    unsigned int hbase = b * p.spec_buf_len;
    RealT s = r_from_params(p.scale_hi, p.scale_lo, p.scale_f64);
    TorusToneMapEntry m = map[t];
    if (m.kind == 0u) {
        Cplx z = half_batch[hbase];
        spec_out[gid] = c_make(r_mul(c_re(z), s), r_zero());
    } else if (m.kind == 2u) {
        Cplx z = half_batch[hbase + m.conj_idx];
        spec_out[gid] = c_conj(c_scale(z, s));
    } else {
        Cplx z = half_batch[hbase + m.pos_idx];
        spec_out[gid] = c_scale(z, s);
    }
}


// ---- Chirp-Z Transform Real Prep & Polyphase Filterbank Channelizer (DDC / DUC) ----

extern "C" __global__ __launch_bounds__(256) void czt_prep_real(
    const RealT* src,
    Cplx* padded,
    const Cplx* pre_chirp,
    BluesteinParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= p.batch * p.m) { return; }
    unsigned int b = gid / p.m;
    unsigned int i = gid - b * p.m;
    if (i < p.n) {
        padded[gid] = c_scale(pre_chirp[i], src[b * p.n + i]);
    } else {
        padded[gid] = c_zero();
    }
}

extern "C" __global__ __launch_bounds__(256) void channelizer_analyze_fir_complex(
    const Cplx* src,
    const RealT* branches,
    Cplx* dst,
    ChannelizerParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.num_frames * p.num_channels;
    if (gid >= total) { return; }
    unsigned int f = gid / p.num_channels;
    unsigned int m = gid - f * p.num_channels;
    unsigned int rev_m = p.num_channels - 1u - m;
    unsigned int max_tap = (f + 1u < p.taps_per_channel) ? (f + 1u) : p.taps_per_channel;
    unsigned int branch_base = m * p.taps_per_channel;

    Cplx acc = c_zero();
    for (unsigned int tap = 0u; tap < max_tap; ++tap) {
        unsigned int src_idx = (f - tap) * p.num_channels + rev_m;
        acc = c_add(acc, c_scale(src[src_idx], branches[branch_base + tap]));
    }
    dst[gid] = acc;
}

extern "C" __global__ __launch_bounds__(256) void channelizer_analyze_fir_real(
    const RealT* src,
    const RealT* branches,
    Cplx* dst,
    ChannelizerParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.num_frames * p.num_channels;
    if (gid >= total) { return; }
    unsigned int f = gid / p.num_channels;
    unsigned int m = gid - f * p.num_channels;
    unsigned int rev_m = p.num_channels - 1u - m;
    unsigned int max_tap = (f + 1u < p.taps_per_channel) ? (f + 1u) : p.taps_per_channel;
    unsigned int branch_base = m * p.taps_per_channel;

    RealT acc = r_zero();
    for (unsigned int tap = 0u; tap < max_tap; ++tap) {
        unsigned int src_idx = (f - tap) * p.num_channels + rev_m;
        acc = r_add(acc, r_mul(src[src_idx], branches[branch_base + tap]));
    }
    dst[gid] = c_make(acc, r_zero());
}

extern "C" __global__ __launch_bounds__(256) void channelizer_synthesize_fir_complex(
    const Cplx* src,
    const RealT* branches,
    Cplx* dst,
    ChannelizerParams p)
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = p.num_frames * p.num_channels;
    if (gid >= total) { return; }
    unsigned int f = gid / p.num_channels;
    unsigned int m = gid - f * p.num_channels;
    unsigned int max_tap = (f + 1u < p.taps_per_channel) ? (f + 1u) : p.taps_per_channel;
    unsigned int branch_base = m * p.taps_per_channel;

    Cplx acc = c_zero();
    for (unsigned int tap = 0u; tap < max_tap; ++tap) {
        unsigned int src_idx = (f - tap) * p.num_channels + m;
        acc = c_add(acc, c_scale(src[src_idx], branches[branch_base + tap]));
    }
    dst[gid] = acc;
}
