// ---- FP32 inline butterfly helpers (shared by Stockham & SRAM mixed-radix kernels) ----

inline void bfly2_f32(float2 v0, float2 v1, thread float2* out) {
    out[0] = v0 + v1;
    out[1] = v0 - v1;
}

inline void bfly3_f32(float2 v0, float2 v1, float2 v2, bool inv, thread float2* out) {
    float2 t1 = v1 + v2;
    float2 t2 = v1 - v2;

    float s = inv ? 0.8660254037844386f : -0.8660254037844386f;
    float2 m1 = v0 - 0.5f * t1;
    float2 m2 = float2(-s * t2.y, s * t2.x);

    out[0] = v0 + t1;
    out[1] = m1 + m2;
    out[2] = m1 - m2;
}

inline void bfly4_f32(float2 v0, float2 v1, float2 v2, float2 v3, bool inv, thread float2* out) {
    float2 t0 = v0 + v2;
    float2 t1 = v0 - v2;
    float2 t2 = v1 + v3;
    float2 t3 = v1 - v3;
    float2 rot = inv ? float2(-t3.y, t3.x) : float2(t3.y, -t3.x);

    out[0] = t0 + t2;
    out[1] = t1 + rot;
    out[2] = t0 - t2;
    out[3] = t1 - rot;
}

inline void bfly5_f32(
    float2 v0, float2 v1, float2 v2, float2 v3, float2 v4,
    bool inv,
    thread float2* out)
{
    float2 t1 = v1 + v4;
    float2 t2 = v2 + v3;
    float2 t3 = v1 - v4;
    float2 t4 = v2 - v3;

    const float c1 = 0.30901699437494745f;
    const float c2 = -0.8090169943749475f;
    float s1 = inv ? 0.9510565162951535f : -0.9510565162951535f;
    float s2 = inv ? 0.5877852522924731f : -0.5877852522924731f;

    float2 r1 = v0 + c1 * t1 + c2 * t2;
    float2 r2 = v0 + c2 * t1 + c1 * t2;
    float2 u1 = s1 * t3 + s2 * t4;
    float2 u2 = s2 * t3 - s1 * t4;
    float2 i1 = float2(-u1.y, u1.x);
    float2 i2 = float2(-u2.y, u2.x);

    out[0] = v0 + t1 + t2;
    out[1] = r1 + i1;
    out[4] = r1 - i1;
    out[2] = r2 + i2;
    out[3] = r2 - i2;
}

inline void bfly7_f32(
    float2 v0, float2 v1, float2 v2, float2 v3, float2 v4, float2 v5, float2 v6,
    bool inv,
    thread float2* out)
{
    float2 t1 = v1 + v6;
    float2 t2 = v2 + v5;
    float2 t3 = v3 + v4;
    float2 d1 = v1 - v6;
    float2 d2 = v2 - v5;
    float2 d3 = v3 - v4;

    const float c1 = 0.6234898018587336f;
    const float c2 = -0.22252093395631434f;
    const float c3 = -0.900968867902419f;
    float s1 = inv ? 0.7818314824680298f : -0.7818314824680298f;
    float s2 = inv ? 0.9749279121818236f : -0.9749279121818236f;
    float s3 = inv ? 0.43388373911755823f : -0.43388373911755823f;

    float2 r1 = v0 + c1 * t1 + c2 * t2 + c3 * t3;
    float2 r2 = v0 + c2 * t1 + c3 * t2 + c1 * t3;
    float2 r3 = v0 + c3 * t1 + c1 * t2 + c2 * t3;
    float2 u1 = s1 * d1 + s2 * d2 + s3 * d3;
    float2 u2 = s2 * d1 - s3 * d2 - s1 * d3;
    float2 u3 = s3 * d1 - s1 * d2 + s2 * d3;
    float2 i1 = float2(-u1.y, u1.x);
    float2 i2 = float2(-u2.y, u2.x);
    float2 i3 = float2(-u3.y, u3.x);

    out[0] = v0 + t1 + t2 + t3;
    out[1] = r1 + i1;
    out[6] = r1 - i1;
    out[2] = r2 + i2;
    out[5] = r2 - i2;
    out[3] = r3 + i3;
    out[4] = r3 - i3;
}

inline void bfly8_f32(
    float2 v0, float2 v1, float2 v2, float2 v3, float2 v4, float2 v5, float2 v6, float2 v7,
    bool inv,
    thread float2* out)
{
    const float s = 0.7071067811865476f;

    float2 a0 = v0 + v4;
    float2 a1 = v0 - v4;
    float2 a2 = v2 + v6;
    float2 a3 = v2 - v6;
    float2 a3_rot = inv ? float2(-a3.y, a3.x) : float2(a3.y, -a3.x);
    float2 e0 = a0 + a2;
    float2 e1 = a1 + a3_rot;
    float2 e2 = a0 - a2;
    float2 e3 = a1 - a3_rot;

    float2 b0 = v1 + v5;
    float2 b1 = v1 - v5;
    float2 b2 = v3 + v7;
    float2 b3 = v3 - v7;
    float2 b3_rot = inv ? float2(-b3.y, b3.x) : float2(b3.y, -b3.x);
    float2 o0 = b0 + b2;
    float2 o1 = b1 + b3_rot;
    float2 o2 = b0 - b2;
    float2 o3 = b1 - b3_rot;

    float2 u1 = inv
        ? float2(s * (o1.x - o1.y), s * (o1.x + o1.y))
        : float2(s * (o1.x + o1.y), s * (o1.y - o1.x));
    float2 u2 = inv ? float2(-o2.y, o2.x) : float2(o2.y, -o2.x);
    float2 u3 = inv
        ? float2(-s * (o3.x + o3.y), s * (o3.x - o3.y))
        : float2(s * (o3.y - o3.x), -s * (o3.x + o3.y));

    out[0] = e0 + o0;
    out[4] = e0 - o0;
    out[1] = e1 + u1;
    out[5] = e1 - u1;
    out[2] = e2 + u2;
    out[6] = e2 - u2;
    out[3] = e3 + u3;
    out[7] = e3 - u3;
}

inline void bfly16_f32(thread const float2* v, bool inv, thread float2* out) {
    const float c8 = 0.9238795325112867f;
    const float s8 = 0.3826834323650898f;
    const float sq = 0.7071067811865476f;

    float2 w1 = inv ? float2(c8, s8) : float2(c8, -s8);
    float2 w2 = inv ? float2(sq, sq) : float2(sq, -sq);
    float2 w3 = inv ? float2(s8, c8) : float2(s8, -c8);
    float2 w6 = inv ? float2(-sq, sq) : float2(-sq, -sq);
    float2 w9 = inv ? float2(-c8, -s8) : float2(-c8, s8);

    float2 c0[4], c1[4], c2[4], c3[4];
    bfly4_f32(v[0], v[4], v[8], v[12], inv, c0);
    bfly4_f32(v[1], v[5], v[9], v[13], inv, c1);
    bfly4_f32(v[2], v[6], v[10], v[14], inv, c2);
    bfly4_f32(v[3], v[7], v[11], v[15], inv, c3);

    float2 r0[4], r1[4], r2[4], r3[4];
    bfly4_f32(c0[0], c1[0], c2[0], c3[0], inv, r0);
    bfly4_f32(c0[1], c_mul(c1[1], w1), c_mul(c2[1], w2), c_mul(c3[1], w3), inv, r1);

    float2 c2_rot = inv ? float2(-c2[2].y, c2[2].x) : float2(c2[2].y, -c2[2].x);
    bfly4_f32(c0[2], c_mul(c1[2], w2), c2_rot, c_mul(c3[2], w6), inv, r2);
    bfly4_f32(c0[3], c_mul(c1[3], w3), c_mul(c2[3], w6), c_mul(c3[3], w9), inv, r3);

    out[0] = r0[0];
    out[1] = r1[0];
    out[2] = r2[0];
    out[3] = r3[0];
    out[4] = r0[1];
    out[5] = r1[1];
    out[6] = r2[1];
    out[7] = r3[1];
    out[8] = r0[2];
    out[9] = r1[2];
    out[10] = r2[2];
    out[11] = r3[2];
    out[12] = r0[3];
    out[13] = r1[3];
    out[14] = r2[3];
    out[15] = r3[3];
}

// ---- FP32 global Stockham kernels ----

kernel void stockham_r2_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant StockhamParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint half_n = p.n >> 1;
    uint total = p.batch * half_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / half_n;
    uint idx = gid - b * half_n;
    uint j = idx / p.q;
    uint lane = idx - j * p.q;

    uint sbase = b * p.n + j * (2u * p.q) + lane;
    uint dbase = b * p.n + j * p.q + lane;
    uint mq = p.m * p.q;

    float2 w1 = twiddles[p.tw_offset + j];
    if (p.inverse != 0u) {
        w1.y = -w1.y;
    }

    float2 out[2];
    bfly2_f32(src[sbase], c_mul(src[sbase + p.q], w1), out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
}

kernel void stockham_r3_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant StockhamParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint third_n = p.n / 3u;
    uint total = p.batch * third_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / third_n;
    uint idx = gid - b * third_n;
    uint j = idx / p.q;
    uint lane = idx - j * p.q;

    uint sbase = b * p.n + j * (3u * p.q) + lane;
    uint dbase = b * p.n + j * p.q + lane;
    uint mq = p.m * p.q;

    bool inv = (p.inverse != 0u);
    uint tw_i = p.tw_offset + 2u * j;
    float2 w1 = twiddles[tw_i];
    float2 w2 = twiddles[tw_i + 1u];

    if (inv) {
        w1.y = -w1.y;
        w2.y = -w2.y;
    }

    float2 out[3];
    bfly3_f32(src[sbase], c_mul(src[sbase + p.q], w1), c_mul(src[sbase + 2u * p.q], w2), inv, out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
}

kernel void stockham_r4_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant StockhamParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint quarter_n = p.n >> 2;
    uint total = p.batch * quarter_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / quarter_n;
    uint idx = gid - b * quarter_n;
    uint j = idx / p.q;
    uint lane = idx - j * p.q;

    uint sbase = b * p.n + j * (4u * p.q) + lane;
    uint dbase = b * p.n + j * p.q + lane;
    uint mq = p.m * p.q;

    bool inv = (p.inverse != 0u);
    uint tw_i = p.tw_offset + 3u * j;
    float2 w1 = twiddles[tw_i];
    float2 w2 = twiddles[tw_i + 1u];
    float2 w3 = twiddles[tw_i + 2u];

    if (inv) {
        w1.y = -w1.y;
        w2.y = -w2.y;
        w3.y = -w3.y;
    }

    float2 out[4];
    bfly4_f32(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        inv,
        out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
}

kernel void stockham_r5_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant StockhamParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint fifth_n = p.n / 5u;
    uint total = p.batch * fifth_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / fifth_n;
    uint idx = gid - b * fifth_n;
    uint j = idx / p.q;
    uint lane = idx - j * p.q;

    uint sbase = b * p.n + j * (5u * p.q) + lane;
    uint dbase = b * p.n + j * p.q + lane;
    uint mq = p.m * p.q;

    bool inv = (p.inverse != 0u);
    uint tw_i = p.tw_offset + 4u * j;
    float2 w1 = twiddles[tw_i];
    float2 w2 = twiddles[tw_i + 1u];
    float2 w3 = twiddles[tw_i + 2u];
    float2 w4 = twiddles[tw_i + 3u];

    if (inv) {
        w1.y = -w1.y;
        w2.y = -w2.y;
        w3.y = -w3.y;
        w4.y = -w4.y;
    }

    float2 out[5];
    bfly5_f32(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        inv,
        out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
}

kernel void stockham_r7_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant StockhamParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint seventh_n = p.n / 7u;
    uint total = p.batch * seventh_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / seventh_n;
    uint idx = gid - b * seventh_n;
    uint j = idx / p.q;
    uint lane = idx - j * p.q;

    uint sbase = b * p.n + j * (7u * p.q) + lane;
    uint dbase = b * p.n + j * p.q + lane;
    uint mq = p.m * p.q;

    bool inv = (p.inverse != 0u);
    uint tw_i = p.tw_offset + 6u * j;
    float2 w1 = twiddles[tw_i];
    float2 w2 = twiddles[tw_i + 1u];
    float2 w3 = twiddles[tw_i + 2u];
    float2 w4 = twiddles[tw_i + 3u];
    float2 w5 = twiddles[tw_i + 4u];
    float2 w6 = twiddles[tw_i + 5u];

    if (inv) {
        w1.y = -w1.y;
        w2.y = -w2.y;
        w3.y = -w3.y;
        w4.y = -w4.y;
        w5.y = -w5.y;
        w6.y = -w6.y;
    }

    float2 out[7];
    bfly7_f32(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        c_mul(src[sbase + 5u * p.q], w5),
        c_mul(src[sbase + 6u * p.q], w6),
        inv,
        out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
    dst[dbase + 5u * mq] = out[5];
    dst[dbase + 6u * mq] = out[6];
}

kernel void stockham_r8_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    device const float2* twiddles [[buffer(2)]],
    constant StockhamParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint eighth_n = p.n >> 3;
    uint total = p.batch * eighth_n;
    if (gid >= total) {
        return;
    }

    uint b = gid / eighth_n;
    uint idx = gid - b * eighth_n;
    uint j = idx / p.q;
    uint lane = idx - j * p.q;

    uint sbase = b * p.n + j * (8u * p.q) + lane;
    uint dbase = b * p.n + j * p.q + lane;
    uint mq = p.m * p.q;

    bool inv = (p.inverse != 0u);
    uint tw_i = p.tw_offset + 7u * j;
    float2 w1 = twiddles[tw_i];
    float2 w2 = twiddles[tw_i + 1u];
    float2 w3 = twiddles[tw_i + 2u];
    float2 w4 = twiddles[tw_i + 3u];
    float2 w5 = twiddles[tw_i + 4u];
    float2 w6 = twiddles[tw_i + 5u];
    float2 w7 = twiddles[tw_i + 6u];

    if (inv) {
        w1.y = -w1.y;
        w2.y = -w2.y;
        w3.y = -w3.y;
        w4.y = -w4.y;
        w5.y = -w5.y;
        w6.y = -w6.y;
        w7.y = -w7.y;
    }

    float2 out[8];
    bfly8_f32(
        src[sbase],
        c_mul(src[sbase + p.q], w1),
        c_mul(src[sbase + 2u * p.q], w2),
        c_mul(src[sbase + 3u * p.q], w3),
        c_mul(src[sbase + 4u * p.q], w4),
        c_mul(src[sbase + 5u * p.q], w5),
        c_mul(src[sbase + 6u * p.q], w6),
        c_mul(src[sbase + 7u * p.q], w7),
        inv,
        out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
    dst[dbase + 5u * mq] = out[5];
    dst[dbase + 6u * mq] = out[6];
    dst[dbase + 7u * mq] = out[7];
}

kernel void scale_copy_f32(
    device const float2* src [[buffer(0)]],
    device float2* dst [[buffer(1)]],
    constant ScaleCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = src[gid] * p.scale_hi;
}
