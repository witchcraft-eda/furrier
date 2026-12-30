// ---- 2D & 3D Tiled Overlap-Save Gather & Scatter Kernels (FP32 / ds_float2 / native FP64) ----

extern "C" __global__ __launch_bounds__(256)
void conv2d_ols_gather(const RealT* src, RealT* tiles, Conv2dOlsParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tile_elems = p.tile_h * p.tile_w;
    unsigned int tiles_per_img = p.tiles_y * p.tiles_x;
    unsigned int total = p.batch * tiles_per_img * tile_elems;
    if (gid >= total) { return; }

    unsigned int tile_idx = gid / tile_elems;
    unsigned int rem = gid - tile_idx * tile_elems;
    unsigned int ty = rem / p.tile_w;
    unsigned int tx = rem - ty * p.tile_w;

    unsigned int b = tile_idx / tiles_per_img;
    unsigned int t_local = tile_idx - b * tiles_per_img;
    unsigned int by = t_local / p.tiles_x;
    unsigned int bx = t_local - by * p.tiles_x;

    int sy = (int)(p.out_y0 + by * p.valid_h + ty) - (int)(p.k_rows - 1u);
    int sx = (int)(p.out_x0 + bx * p.valid_w + tx) - (int)(p.k_cols - 1u);

    if (sy >= 0 && sy < (int)p.in_rows && sx >= 0 && sx < (int)p.in_cols) {
        unsigned int img_base = b * p.in_rows * p.in_cols;
        tiles[gid] = src[img_base + (unsigned int)sy * p.in_cols + (unsigned int)sx];
    } else {
        tiles[gid] = r_zero();
    }
}

extern "C" __global__ __launch_bounds__(256)
void conv2d_ols_scatter(const RealT* tiles, RealT* dst, Conv2dOlsParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int out_elems = p.out_rows * p.out_cols;
    unsigned int total = p.batch * out_elems;
    if (gid >= total) { return; }

    unsigned int b = gid / out_elems;
    unsigned int rem = gid - b * out_elems;
    unsigned int oy = rem / p.out_cols;
    unsigned int ox = rem - oy * p.out_cols;

    unsigned int by = oy / p.valid_h;
    unsigned int ly = oy - by * p.valid_h;
    unsigned int bx = ox / p.valid_w;
    unsigned int lx = ox - bx * p.valid_w;

    unsigned int ty = ly + (p.k_rows - 1u);
    unsigned int tx = lx + (p.k_cols - 1u);

    unsigned int tiles_per_img = p.tiles_y * p.tiles_x;
    unsigned int tile_idx = b * tiles_per_img + by * p.tiles_x + bx;
    unsigned int tile_base = tile_idx * (p.tile_h * p.tile_w);

    dst[gid] = tiles[tile_base + ty * p.tile_w + tx];
}

extern "C" __global__ __launch_bounds__(256)
void conv3d_ols_gather(const RealT* src, RealT* tiles, Conv3dOlsParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tile_plane = p.tile_d1 * p.tile_d2;
    unsigned int tile_elems = p.tile_d0 * tile_plane;
    unsigned int tiles_plane = p.tiles_1 * p.tiles_2;
    unsigned int tiles_per_vol = p.tiles_0 * tiles_plane;
    unsigned int total = p.batch * tiles_per_vol * tile_elems;
    if (gid >= total) { return; }

    unsigned int tile_idx = gid / tile_elems;
    unsigned int rem = gid - tile_idx * tile_elems;
    unsigned int tz = rem / tile_plane;
    unsigned int rem_xy = rem - tz * tile_plane;
    unsigned int ty = rem_xy / p.tile_d2;
    unsigned int tx = rem_xy - ty * p.tile_d2;

    unsigned int b = tile_idx / tiles_per_vol;
    unsigned int t_local = tile_idx - b * tiles_per_vol;
    unsigned int bz = t_local / tiles_plane;
    unsigned int t_xy = t_local - bz * tiles_plane;
    unsigned int by = t_xy / p.tiles_2;
    unsigned int bx = t_xy - by * p.tiles_2;

    int sz = (int)(p.out_z0 + bz * p.valid_d0 + tz) - (int)(p.k_d0 - 1u);
    int sy = (int)(p.out_y0 + by * p.valid_d1 + ty) - (int)(p.k_d1 - 1u);
    int sx = (int)(p.out_x0 + bx * p.valid_d2 + tx) - (int)(p.k_d2 - 1u);

    if (sz >= 0 && sz < (int)p.in_d0
        && sy >= 0 && sy < (int)p.in_d1
        && sx >= 0 && sx < (int)p.in_d2)
    {
        unsigned int in_plane = p.in_d1 * p.in_d2;
        unsigned int vol_base = b * p.in_d0 * in_plane;
        tiles[gid] = src[vol_base + (unsigned int)sz * in_plane
                         + (unsigned int)sy * p.in_d2 + (unsigned int)sx];
    } else {
        tiles[gid] = r_zero();
    }
}

extern "C" __global__ __launch_bounds__(256)
void conv3d_ols_scatter(const RealT* tiles, RealT* dst, Conv3dOlsParams p) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int out_plane = p.out_d1 * p.out_d2;
    unsigned int out_elems = p.out_d0 * out_plane;
    unsigned int total = p.batch * out_elems;
    if (gid >= total) { return; }

    unsigned int b = gid / out_elems;
    unsigned int rem = gid - b * out_elems;
    unsigned int oz = rem / out_plane;
    unsigned int rem_xy = rem - oz * out_plane;
    unsigned int oy = rem_xy / p.out_d2;
    unsigned int ox = rem_xy - oy * p.out_d2;

    unsigned int bz = oz / p.valid_d0;
    unsigned int lz = oz - bz * p.valid_d0;
    unsigned int by = oy / p.valid_d1;
    unsigned int ly = oy - by * p.valid_d1;
    unsigned int bx = ox / p.valid_d2;
    unsigned int lx = ox - bx * p.valid_d2;

    unsigned int tz = lz + (p.k_d0 - 1u);
    unsigned int ty = ly + (p.k_d1 - 1u);
    unsigned int tx = lx + (p.k_d2 - 1u);

    unsigned int tiles_plane = p.tiles_1 * p.tiles_2;
    unsigned int tiles_per_vol = p.tiles_0 * tiles_plane;
    unsigned int tile_idx = b * tiles_per_vol + bz * tiles_plane + by * p.tiles_2 + bx;
    unsigned int tile_plane = p.tile_d1 * p.tile_d2;
    unsigned int tile_base = tile_idx * (p.tile_d0 * tile_plane);

    dst[gid] = tiles[tile_base + tz * tile_plane + ty * p.tile_d2 + tx];
}
