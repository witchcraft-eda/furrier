// ---- Complex FP32 helpers ----

inline float2 c_mul(float2 a, float2 b) {
    return float2(metal::fma(a.x, b.x, -(a.y * b.y)), metal::fma(a.x, b.y, a.y * b.x));
}

inline float2 c_conj(float2 a) {
    return float2(a.x, -a.y);
}

// ---- Complex Double-Single helpers: float4(re_hi, re_lo, im_hi, im_lo) ----

// Branchless double-single (~48-bit) arithmetic for finite FFT / spectral transforms.
// Eliminates 3 `isfinite` branches per `ds_mul` (12 branches per `cds_mul`) and trims
// redundant low-word TwoSum ops while preserving ~48-bit accuracy on finite inputs.
inline float2 fft_ds_add(float2 a, float2 b) {
    float2 s = ds_two_sum(a.x, b.x);
    return ds_quick_two_sum(s.x, s.y + (a.y + b.y));
}

inline float2 fft_ds_sub(float2 a, float2 b) {
    return fft_ds_add(a, float2(-b.x, -b.y));
}

inline float2 fft_ds_mul(float2 a, float2 b) {
    float p_hi = a.x * b.x;
    float p_lo = metal::fma(a.x, b.x, -p_hi);
    float c = metal::fma(a.x, b.y, metal::fma(a.y, b.x, p_lo));
    return ds_quick_two_sum(p_hi, c);
}

inline float2 fft_ds_mul_f32(float2 a, float s) {
    float p_hi = a.x * s;
    float p_lo = metal::fma(a.x, s, -p_hi);
    return ds_quick_two_sum(p_hi, metal::fma(a.y, s, p_lo));
}

inline float4 cds_add(float4 a, float4 b) {
    float2 re = fft_ds_add(a.xy, b.xy);
    float2 im = fft_ds_add(a.zw, b.zw);
    return float4(re.x, re.y, im.x, im.y);
}

inline float4 cds_sub(float4 a, float4 b) {
    float2 re = fft_ds_sub(a.xy, b.xy);
    float2 im = fft_ds_sub(a.zw, b.zw);
    return float4(re.x, re.y, im.x, im.y);
}

inline float4 cds_conj(float4 a) {
    return float4(a.x, a.y, -a.z, -a.w);
}

inline float4 cds_mul(float4 a, float4 b) {
    float2 re = fft_ds_sub(fft_ds_mul(a.xy, b.xy), fft_ds_mul(a.zw, b.zw));
    float2 im = fft_ds_add(fft_ds_mul(a.xy, b.zw), fft_ds_mul(a.zw, b.xy));
    return float4(re.x, re.y, im.x, im.y);
}

inline float4 cds_scale(float4 a, float2 s) {
    float2 re = fft_ds_mul(a.xy, s);
    float2 im = fft_ds_mul(a.zw, s);
    return float4(re.x, re.y, im.x, im.y);
}

inline float4 cds_scale_f32(float4 a, float s) {
    float2 re = fft_ds_mul_f32(a.xy, s);
    float2 im = fft_ds_mul_f32(a.zw, s);
    return float4(re.x, re.y, im.x, im.y);
}

// ---- Kernel Parameter Structs (must match Rust #[repr(C)] MetalPod structs) ----

struct TgRadix2Params {
    uint n;
    uint log2_n;
    uint inverse;
    float scale;
};

struct TgRadix2DsParams {
    uint n;
    uint log2_n;
    uint inverse;
    uint _pad0;
    float scale_hi;
    float scale_lo;
    uint _pad1;
    uint _pad2;
};

struct TgRadix2BatchedParams {
    uint n;
    uint log2_n;
    uint inverse;
    uint batch;
    uint ffts_per_tg;
    uint _pad0;
    float scale_hi;
    float scale_lo;
};

struct TgHighRadixParams {
    uint n;
    uint log2_n;
    uint num_stages;
    uint inverse;
    float scale_hi;
    float scale_lo;
    uint _pad0;
    uint _pad1;
    uint radices[6];
    uint _pad2;
    uint _pad3;
};

struct TgMixedParams {
    uint n;
    uint num_stages;
    uint inverse;
    uint batch;
    float scale_hi;
    float scale_lo;
    uint ffts_per_tg;
    uint sram_stride;
    uint radices[8];
    uint ms[8];
    uint qs[8];
    uint tw_offsets[8];
};

struct StockhamParams {
    uint n;
    uint m;
    uint q;
    uint batch;
    uint tw_offset;
    uint inverse;
    uint _pad0;
    uint _pad1;
};

struct FourStepTwiddleParams {
    uint total;
    uint mat_len;
    uint inverse;
    uint _pad0;
};

struct ScaleCopyParams {
    uint count;
    float scale_hi;
    float scale_lo;
    uint _pad;
};

struct BluesteinParams {
    uint n;
    uint m;
    uint batch;
    uint inverse;
    float scale_hi;
    float scale_lo;
    uint _pad0;
    uint _pad1;
};

struct RfftParams {
    uint n;
    uint half_n;
    uint spec_len;
    uint batch;
    float scale;
    float scale_lo;
    uint _pad1;
    uint _pad2;
};

struct TransposeParams {
    uint rows;
    uint cols;
    uint batch;
    uint _pad;
};

struct DctParams {
    uint n;
    uint spec_len;
    uint batch;
    uint flags;
    float scale0_hi;
    float scale0_lo;
    float scale_hi;
    float scale_lo;
};

struct CmulBroadcastParams {
    uint total;
    uint spec_len;
    uint conjugate;
    uint _pad;
};

struct StftFrameParams {
    uint signal_len;
    uint win_len;
    uint hop_len;
    uint nfft;
    uint pad_or_detrend;
    uint num_frames;
    uint batch;
    uint _pad0;
    float inv_win_hi;
    float inv_win_lo;
    uint _pad1;
    uint _pad2;
};

struct WelchAccumParams {
    uint nfft;
    uint spec_len;
    uint out_bins;
    uint num_segments;
    uint batch;
    uint flags;
    float inv_scale_hi;
    float inv_scale_lo;
};

struct TorusParams {
    uint num_tones;
    uint spec_buf_len;
    uint batch;
    uint _pad0;
    float inv_s_hi;
    float inv_s_lo;
    uint _pad1;
    uint _pad2;
};

struct NufftParams {
    uint n0;
    uint n1;
    uint n2;
    uint nf0;
    uint nf1;
    uint nf2;
    uint nb0;
    uint nb1;
    uint nb2;
    uint bin_size0;
    uint bin_size1;
    uint bin_size2;
    uint num_points;
    uint kernel_width;
    uint batch;
    uint _pad1;
    float beta_hi;
    float beta_lo;
    float half_w_hi;
    float half_w_lo;
    float inv_half_w_hi;
    float inv_half_w_lo;
    float inv_h_hi;
    float inv_h_lo;
};

struct NufftScanParams {
    uint count;
    uint num_blocks;
    uint write_total;
    uint _pad0;
};

struct ChannelizerParams {
    uint num_channels;
    uint taps_per_channel;
    uint num_frames;
    uint _pad0;
};

struct ApftParams {
    uint num_tones;
    uint num_real;
    uint num_samples;
    uint batch;
};

struct Conv1dTgParams {
    uint half_n;
    uint log2_half;
    uint num_stages;
    uint src_len;
    uint src_stride;
    uint total_src;
    uint out_len;
    uint out_stride;
    uint total_out;
    uint flags;
    uint frame_offset;
    uint frame_step;
    float inv_n_hi;
    float inv_n_lo;
    uint _pad0;
    uint _pad1;
    uint radices[6];
    uint _pad2;
    uint _pad3;
};

struct Conv2dOlsParams {
    uint in_rows;
    uint in_cols;
    uint out_rows;
    uint out_cols;
    uint k_rows;
    uint k_cols;
    uint tile_h;
    uint tile_w;
    uint valid_h;
    uint valid_w;
    uint tiles_y;
    uint tiles_x;
    uint out_y0;
    uint out_x0;
    uint batch;
    uint _pad0;
};

struct Conv3dOlsParams {
    uint in_d0;
    uint in_d1;
    uint in_d2;
    uint out_d0;
    uint out_d1;
    uint out_d2;
    uint k_d0;
    uint k_d1;
    uint k_d2;
    uint tile_d0;
    uint tile_d1;
    uint tile_d2;
    uint valid_d0;
    uint valid_d1;
    uint valid_d2;
    uint tiles_0;
    uint tiles_1;
    uint tiles_2;
    uint out_z0;
    uint out_y0;
    uint out_x0;
    uint batch;
    uint _pad0;
    uint _pad1;
};

struct ZeroFillParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Bf16ConvertParams {
    uint count;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};
