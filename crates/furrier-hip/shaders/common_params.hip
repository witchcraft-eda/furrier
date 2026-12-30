struct LdsMixedParams {
    unsigned int n;
    unsigned int num_stages;
    unsigned int inverse;
    unsigned int batch;
    float scale_hi;
    float scale_lo;
    double scale_f64;
    unsigned int radices[10];
    unsigned int ms[10];
    unsigned int qs[10];
    unsigned int tw_offsets[10];
};

struct Wave32FftParams {
    unsigned int n;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct FourStepPassParams {
    unsigned int n1;
    unsigned int n2;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
    unsigned int need_scale;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct StockhamParams {
    unsigned int n;
    unsigned int m;
    unsigned int q;
    unsigned int batch;
    unsigned int tw_offset;
    unsigned int inverse;
    unsigned int _pad0;
    unsigned int _pad1;
};

struct FourStepTwiddleParams {
    unsigned int total;
    unsigned int mat_len;
    unsigned int inverse;
    unsigned int _pad0;
};

struct ScaleCopyParams {
    unsigned int count;
    unsigned int _pad0;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct BluesteinParams {
    unsigned int n;
    unsigned int m;
    unsigned int batch;
    unsigned int inverse;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct RfftParams {
    unsigned int n;
    unsigned int half_n;
    unsigned int spec_len;
    unsigned int batch;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct RfftWave32Params {
    unsigned int half_n;
    unsigned int spec_len;
    unsigned int batch;
    unsigned int p_cap;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct TransposeParams {
    unsigned int rows;
    unsigned int cols;
    unsigned int batch;
    unsigned int _pad;
};

struct PointwiseMulParams {
    unsigned int spec_len;
    unsigned int batch;
};

struct ConvolveBlocksParams {
    unsigned int sig_len;
    unsigned int full_len;
    unsigned int block_len;
    unsigned int fft_len;
    unsigned int num_blocks;
    unsigned int _pad;
};

struct IstftOverlapParams {
    unsigned int target_len;
    unsigned int win_len;
    unsigned int hop_len;
    unsigned int nfft;
    unsigned int num_frames;
    unsigned int pad_left;
};

struct PsdAccumParams {
    unsigned int spec_len;
    unsigned int num_segments;
    unsigned int one_sided;
    unsigned int nfft;
    double scale_f64;
};

struct WindowFrameParams {
    unsigned int sig_len;
    unsigned int seg_len;
    unsigned int hop_len;
    unsigned int nfft;
    unsigned int num_frames;
    unsigned int pad_left;
    unsigned int detrend_mode; // 0 = none, 1 = constant, 2 = linear
    unsigned int _pad;
};

struct TorusToneMapEntry {
    unsigned int pos_idx;
    unsigned int conj_idx;
    unsigned int kind; // 0 = DC, 1 = Direct, 2 = Conjugated, 3 = DcCol
    unsigned int _pad;
};

struct TorusDenseScatterEntry {
    unsigned int mode; // 0 = Zero, 1 = Direct, 2 = Conjugated, 3 = DC0
    unsigned int tone_idx;
};

struct TorusMapParams {
    unsigned int num_tones;
    unsigned int spec_buf_len;
    unsigned int batch;
    unsigned int _pad;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct NufftDeconvParams {
    unsigned int n_modes;
    unsigned int n_grid;
    unsigned int sign_pos;
    unsigned int _pad;
};

struct NufftDeconv2dParams {
    unsigned int m1;
    unsigned int m2;
    unsigned int g1;
    unsigned int g2;
    unsigned int sign_pos;
    unsigned int _pad;
};

struct NufftInterp1dParams {
    unsigned int n_pts;
    unsigned int n_grid;
    unsigned int width;
    unsigned int _pad;
    double beta;
};

struct NufftInterp2dParams {
    unsigned int n_pts;
    unsigned int g1;
    unsigned int g2;
    unsigned int width;
    double beta;
};

struct NufftDeconv3dParams {
    unsigned int m1;
    unsigned int m2;
    unsigned int m3;
    unsigned int g1;
    unsigned int g2;
    unsigned int g3;
    unsigned int sign_pos;
    unsigned int _pad;
};

struct NufftInterp3dParams {
    unsigned int n_pts;
    unsigned int g1;
    unsigned int g2;
    unsigned int g3;
    unsigned int width;
    unsigned int _pad;
    double beta;
};

struct ApftBatchParams {
    unsigned int num_samples;
    unsigned int num_tones;
    unsigned int num_dof;
    unsigned int batch;
};

struct ZeroU32Params {
    unsigned int count_u32;
    unsigned int _pad;
};

struct ThreeStepP1Params {
    unsigned int n1;
    unsigned int n2;
    unsigned int n3;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
};

struct ThreeStepP2Params {
    unsigned int n1;
    unsigned int n2;
    unsigned int n3;
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
};

struct Fft2dLdsParams {
    unsigned int batch;
    unsigned int inverse;
    unsigned int p_cap;
    unsigned int need_scale;
    float scale_hi;
    float scale_lo;
    double scale_f64;
};

struct DctParams {
    unsigned int n;
    unsigned int spec_len;
    unsigned int batch;
    unsigned int flags;
    float scale0_hi;
    float scale0_lo;
    float scale_hi;
    float scale_lo;
    double scale0_f64;
    double scale_f64;
};

struct ChannelizerParams {
    unsigned int num_channels;
    unsigned int taps_per_channel;
    unsigned int num_frames;
    unsigned int _pad0;
};

struct NufftBatched1dParams {
    unsigned int n_pts;
    unsigned int n_grid;
    unsigned int width;
    unsigned int batch;
    double beta;
};

struct NufftDeconvBatchedParams {
    unsigned int n_modes;
    unsigned int n_grid;
    unsigned int batch;
    unsigned int sign_pos;
};

struct TcFftParams {
    unsigned int n;
    unsigned int batch;
    unsigned int inverse;
    unsigned int flags;
    float scale;
    unsigned int _pad0;
};

struct Conv2dOlsParams {
    unsigned int in_rows;
    unsigned int in_cols;
    unsigned int out_rows;
    unsigned int out_cols;
    unsigned int k_rows;
    unsigned int k_cols;
    unsigned int tile_h;
    unsigned int tile_w;
    unsigned int valid_h;
    unsigned int valid_w;
    unsigned int tiles_y;
    unsigned int tiles_x;
    unsigned int out_y0;
    unsigned int out_x0;
    unsigned int batch;
    unsigned int _pad0;
};

struct Conv3dOlsParams {
    unsigned int in_d0;
    unsigned int in_d1;
    unsigned int in_d2;
    unsigned int out_d0;
    unsigned int out_d1;
    unsigned int out_d2;
    unsigned int k_d0;
    unsigned int k_d1;
    unsigned int k_d2;
    unsigned int tile_d0;
    unsigned int tile_d1;
    unsigned int tile_d2;
    unsigned int valid_d0;
    unsigned int valid_d1;
    unsigned int valid_d2;
    unsigned int tiles_0;
    unsigned int tiles_1;
    unsigned int tiles_2;
    unsigned int out_z0;
    unsigned int out_y0;
    unsigned int out_x0;
    unsigned int batch;
    unsigned int _pad0;
    unsigned int _pad1;
};

// 32-bank conflict-free LDS indexing for RDNA 4 (32 banks x 4B):
// Strictly injective and 0-conflict for every power-of-2 stride 1..1024.
__device__ __forceinline__ unsigned int pad32(unsigned int i) {
    return i + (i >> 5) + (i >> 10);
}

// Strict 0-bank-conflict bijections for zero-padding exact-power-of-2 LDS tiles:
__device__ __forceinline__ unsigned int swz_32x32(unsigned int r, unsigned int c) {
    return (r << 5) | (c ^ r);
}
__device__ __forceinline__ unsigned int swz_16x64(unsigned int r, unsigned int c) {
    return (r << 6) | (c ^ ((r & 7u) << 3) ^ ((c & 48u) >> 3));
}
__device__ __forceinline__ unsigned int swz1024(unsigned int i) {
    return i ^ (((i >> 4) & 7u) | (((i >> 8) & 3u) << 3));
}
__device__ __forceinline__ unsigned int swz4096(unsigned int i) {
    return i ^ ((i >> 5) & 7u) ^ (((i >> 6) & 3u) << 3);
}
__device__ __forceinline__ unsigned int swz_16x256(unsigned int c, unsigned int r) {
    return (c << 8) | (r ^ ((c & 1u) << 4) ^ ((c >> 1) << 1));
}
__device__ __forceinline__ unsigned int swz_16x512(unsigned int c, unsigned int r) {
    return (c << 9) | (r ^ (c << 1));
}

#ifdef FURRIER_GFX12
// Native RDNA 4 (gfx1201) Row-DPP & permlane16/permlanex16 lane shuffles (ZERO ds_bpermute!).
__device__ __forceinline__ float dpp_xor1_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xB1, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor2_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4E, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor4_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x164, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor8_f32(float v) {
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x168, 0xf, 0xf, true));
}
__device__ __forceinline__ float dpp_xor16_f32(float v) {
    unsigned int u = __float_as_uint(v);
    u = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
    return __uint_as_float(u);
}
// Exact 5-bit lane reversal across wave32 using 1x v_permlane16 + 1x v_permlanex16 (0 ds_bpermute!).
__device__ __forceinline__ float dpp_rev5_f32(float v, unsigned int lane) {
    unsigned int u = __float_as_uint(v);
    unsigned int y = __builtin_amdgcn_permlane16(u, u, 0xDC549810u, 0xFE76BA32u, false, false);
    unsigned int z = __builtin_amdgcn_permlanex16(y, y, 0x67452301u, 0xEFCDAB89u, false, false);
    bool same = ((lane >> 4) == (lane & 1u));
    return __uint_as_float(same ? y : z);
}
#endif
