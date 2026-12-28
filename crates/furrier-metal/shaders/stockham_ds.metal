// ---- Double-Single (~48-bit) inline butterfly helpers ----

inline void bfly2_ds(float4 v0, float4 v1, thread float4* out) {
    out[0] = cds_add(v0, v1);
    out[1] = cds_sub(v0, v1);
}

inline void bfly3_ds(float4 v0, float4 v1, float4 v2, bool inv, thread float4* out) {
    float4 t1 = cds_add(v1, v2);
    float4 t2 = cds_sub(v1, v2);

    // Exact 48-bit split of sqrt(3)/2
    const float2 s_abs = float2(8.660253882408142e-01f, 1.554362441712113e-08f);
    float2 s = inv ? s_abs : float2(-s_abs.x, -s_abs.y);

    // Multiplying by exact power-of-two 0.5 decrements exponents without rounding error.
    float4 half_t1 = t1 * 0.5f;
    float4 m1 = cds_sub(v0, half_t1);
    float4 st2 = cds_scale(t2, s);
    float4 m2 = float4(-st2.z, -st2.w, st2.x, st2.y);

    out[0] = cds_add(v0, t1);
    out[1] = cds_add(m1, m2);
    out[2] = cds_sub(m1, m2);
}

inline void bfly4_ds(float4 v0, float4 v1, float4 v2, float4 v3, bool inv, thread float4* out) {
    float4 t0 = cds_add(v0, v2);
    float4 t1 = cds_sub(v0, v2);
    float4 t2 = cds_add(v1, v3);
    float4 t3 = cds_sub(v1, v3);
    float4 rot = inv
        ? float4(-t3.z, -t3.w, t3.x, t3.y)
        : float4(t3.z, t3.w, -t3.x, -t3.y);

    out[0] = cds_add(t0, t2);
    out[1] = cds_add(t1, rot);
    out[2] = cds_sub(t0, t2);
    out[3] = cds_sub(t1, rot);
}

inline void bfly5_ds(
    float4 v0, float4 v1, float4 v2, float4 v3, float4 v4,
    bool inv,
    thread float4* out)
{
    float4 t1 = cds_add(v1, v4);
    float4 t2 = cds_add(v2, v3);
    float4 t3 = cds_sub(v1, v4);
    float4 t4 = cds_sub(v2, v3);

    // Exact 48-bit splits for cos/sin(2*pi/5, 4*pi/5)
    const float2 c1 = float2(3.0901700258255005e-01f, -8.20760261428946e-09f);
    const float2 c2 = float2(-8.0901700258255005e-01f, 8.20760261428946e-09f);
    const float2 s1_abs = float2(9.510565400123596e-01f, -2.37172060418276e-08f);
    const float2 s2_abs = float2(5.877852439880371e-01f, 8.30443597517549e-09f);
    float2 s1 = inv ? s1_abs : float2(-s1_abs.x, -s1_abs.y);
    float2 s2 = inv ? s2_abs : float2(-s2_abs.x, -s2_abs.y);

    float4 r1 = cds_add(v0, cds_add(cds_scale(t1, c1), cds_scale(t2, c2)));
    float4 r2 = cds_add(v0, cds_add(cds_scale(t1, c2), cds_scale(t2, c1)));
    float4 u1 = cds_add(cds_scale(t3, s1), cds_scale(t4, s2));
    float4 u2 = cds_sub(cds_scale(t3, s2), cds_scale(t4, s1));
    float4 i1 = float4(-u1.z, -u1.w, u1.x, u1.y);
    float4 i2 = float4(-u2.z, -u2.w, u2.x, u2.y);

    out[0] = cds_add(v0, cds_add(t1, t2));
    out[1] = cds_add(r1, i1);
    out[4] = cds_sub(r1, i1);
    out[2] = cds_add(r2, i2);
    out[3] = cds_sub(r2, i2);
}

inline void bfly7_ds(
    float4 v0, float4 v1, float4 v2, float4 v3, float4 v4, float4 v5, float4 v6,
    bool inv,
    thread float4* out)
{
    float4 t1 = cds_add(v1, v6);
    float4 t2 = cds_add(v2, v5);
    float4 t3 = cds_add(v3, v4);
    float4 d1 = cds_sub(v1, v6);
    float4 d2 = cds_sub(v2, v5);
    float4 d3 = cds_sub(v3, v4);

    // Exact 48-bit splits for cos/sin(2*pi*k/7), k = 1, 2, 3
    const float2 c1 = float2(6.23489797115325928e-01f, 4.74340744460732822e-09f);
    const float2 c2 = float2(-2.22520932551986694e-01f, -1.40111566793166276e-09f);
    const float2 c3 = float2(-9.00968849658966064e-01f, -1.82434529705233217e-08f);
    const float2 s1_abs = float2(7.81831502914428711e-01f, -2.04463983521918635e-08f);
    const float2 s2_abs = float2(9.74927902221679688e-01f, 9.96014382081966687e-09f);
    const float2 s3_abs = float2(4.33883726596832275e-01f, 1.25207257894999202e-08f);
    float2 s1 = inv ? s1_abs : float2(-s1_abs.x, -s1_abs.y);
    float2 s2 = inv ? s2_abs : float2(-s2_abs.x, -s2_abs.y);
    float2 s3 = inv ? s3_abs : float2(-s3_abs.x, -s3_abs.y);

    float4 r1 = cds_add(v0, cds_add(cds_add(cds_scale(t1, c1), cds_scale(t2, c2)), cds_scale(t3, c3)));
    float4 r2 = cds_add(v0, cds_add(cds_add(cds_scale(t1, c2), cds_scale(t2, c3)), cds_scale(t3, c1)));
    float4 r3 = cds_add(v0, cds_add(cds_add(cds_scale(t1, c3), cds_scale(t2, c1)), cds_scale(t3, c2)));
    float4 u1 = cds_add(cds_add(cds_scale(d1, s1), cds_scale(d2, s2)), cds_scale(d3, s3));
    float4 u2 = cds_sub(cds_sub(cds_scale(d1, s2), cds_scale(d2, s3)), cds_scale(d3, s1));
    float4 u3 = cds_add(cds_sub(cds_scale(d1, s3), cds_scale(d2, s1)), cds_scale(d3, s2));
    float4 i1 = float4(-u1.z, -u1.w, u1.x, u1.y);
    float4 i2 = float4(-u2.z, -u2.w, u2.x, u2.y);
    float4 i3 = float4(-u3.z, -u3.w, u3.x, u3.y);

    out[0] = cds_add(v0, cds_add(cds_add(t1, t2), t3));
    out[1] = cds_add(r1, i1);
    out[6] = cds_sub(r1, i1);
    out[2] = cds_add(r2, i2);
    out[5] = cds_sub(r2, i2);
    out[3] = cds_add(r3, i3);
    out[4] = cds_sub(r3, i3);
}

inline void bfly8_ds(
    float4 v0, float4 v1, float4 v2, float4 v3, float4 v4, float4 v5, float4 v6, float4 v7,
    bool inv,
    thread float4* out)
{
    // Exact 48-bit split of 1/sqrt(2)
    const float2 sqrt1_2 = float2(7.07106769084930420e-01f, 1.21016174858823433e-08f);

    float4 a0 = cds_add(v0, v4);
    float4 a1 = cds_sub(v0, v4);
    float4 a2 = cds_add(v2, v6);
    float4 a3 = cds_sub(v2, v6);
    float4 a3_rot = inv
        ? float4(-a3.z, -a3.w, a3.x, a3.y)
        : float4(a3.z, a3.w, -a3.x, -a3.y);
    float4 e0 = cds_add(a0, a2);
    float4 e1 = cds_add(a1, a3_rot);
    float4 e2 = cds_sub(a0, a2);
    float4 e3 = cds_sub(a1, a3_rot);

    float4 b0 = cds_add(v1, v5);
    float4 b1 = cds_sub(v1, v5);
    float4 b2 = cds_add(v3, v7);
    float4 b3 = cds_sub(v3, v7);
    float4 b3_rot = inv
        ? float4(-b3.z, -b3.w, b3.x, b3.y)
        : float4(b3.z, b3.w, -b3.x, -b3.y);
    float4 o0 = cds_add(b0, b2);
    float4 o1 = cds_add(b1, b3_rot);
    float4 o2 = cds_sub(b0, b2);
    float4 o3 = cds_sub(b1, b3_rot);

    float2 o1_sum = fft_ds_add(o1.xy, o1.zw);
    float2 o1_diff = fft_ds_sub(o1.xy, o1.zw);
    float2 u1_re = fft_ds_mul(inv ? o1_diff : o1_sum, sqrt1_2);
    float2 u1_im = fft_ds_mul(inv ? o1_sum : float2(-o1_diff.x, -o1_diff.y), sqrt1_2);
    float4 u1 = float4(u1_re.x, u1_re.y, u1_im.x, u1_im.y);

    float4 u2 = inv
        ? float4(-o2.z, -o2.w, o2.x, o2.y)
        : float4(o2.z, o2.w, -o2.x, -o2.y);

    float2 o3_sum = fft_ds_add(o3.xy, o3.zw);
    float2 o3_diff = fft_ds_sub(o3.xy, o3.zw);
    float2 neg_o3_sum = float2(-o3_sum.x, -o3_sum.y);
    float2 u3_re = fft_ds_mul(inv ? neg_o3_sum : float2(-o3_diff.x, -o3_diff.y), sqrt1_2);
    float2 u3_im = fft_ds_mul(inv ? o3_diff : neg_o3_sum, sqrt1_2);
    float4 u3 = float4(u3_re.x, u3_re.y, u3_im.x, u3_im.y);

    out[0] = cds_add(e0, o0);
    out[4] = cds_sub(e0, o0);
    out[1] = cds_add(e1, u1);
    out[5] = cds_sub(e1, u1);
    out[2] = cds_add(e2, u2);
    out[6] = cds_sub(e2, u2);
    out[3] = cds_add(e3, u3);
    out[7] = cds_sub(e3, u3);
}

// ---- Double-Single global Stockham kernels ----

kernel void stockham_r2_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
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

    float4 w1 = twiddles[p.tw_offset + j];
    if (p.inverse != 0u) {
        w1 = cds_conj(w1);
    }

    float4 out[2];
    bfly2_ds(src[sbase], cds_mul(src[sbase + p.q], w1), out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
}

kernel void stockham_r3_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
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
    float4 w1 = twiddles[tw_i];
    float4 w2 = twiddles[tw_i + 1u];

    if (inv) {
        w1 = cds_conj(w1);
        w2 = cds_conj(w2);
    }

    float4 out[3];
    bfly3_ds(src[sbase], cds_mul(src[sbase + p.q], w1), cds_mul(src[sbase + 2u * p.q], w2), inv, out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
}

kernel void stockham_r4_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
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
    float4 w1 = twiddles[tw_i];
    float4 w2 = twiddles[tw_i + 1u];
    float4 w3 = twiddles[tw_i + 2u];

    if (inv) {
        w1 = cds_conj(w1);
        w2 = cds_conj(w2);
        w3 = cds_conj(w3);
    }

    float4 out[4];
    bfly4_ds(
        src[sbase],
        cds_mul(src[sbase + p.q], w1),
        cds_mul(src[sbase + 2u * p.q], w2),
        cds_mul(src[sbase + 3u * p.q], w3),
        inv,
        out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
}

kernel void stockham_r5_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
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
    float4 w1 = twiddles[tw_i];
    float4 w2 = twiddles[tw_i + 1u];
    float4 w3 = twiddles[tw_i + 2u];
    float4 w4 = twiddles[tw_i + 3u];

    if (inv) {
        w1 = cds_conj(w1);
        w2 = cds_conj(w2);
        w3 = cds_conj(w3);
        w4 = cds_conj(w4);
    }

    float4 out[5];
    bfly5_ds(
        src[sbase],
        cds_mul(src[sbase + p.q], w1),
        cds_mul(src[sbase + 2u * p.q], w2),
        cds_mul(src[sbase + 3u * p.q], w3),
        cds_mul(src[sbase + 4u * p.q], w4),
        inv,
        out);

    dst[dbase] = out[0];
    dst[dbase + mq] = out[1];
    dst[dbase + 2u * mq] = out[2];
    dst[dbase + 3u * mq] = out[3];
    dst[dbase + 4u * mq] = out[4];
}

kernel void stockham_r7_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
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
    float4 w1 = twiddles[tw_i];
    float4 w2 = twiddles[tw_i + 1u];
    float4 w3 = twiddles[tw_i + 2u];
    float4 w4 = twiddles[tw_i + 3u];
    float4 w5 = twiddles[tw_i + 4u];
    float4 w6 = twiddles[tw_i + 5u];

    if (inv) {
        w1 = cds_conj(w1);
        w2 = cds_conj(w2);
        w3 = cds_conj(w3);
        w4 = cds_conj(w4);
        w5 = cds_conj(w5);
        w6 = cds_conj(w6);
    }

    float4 out[7];
    bfly7_ds(
        src[sbase],
        cds_mul(src[sbase + p.q], w1),
        cds_mul(src[sbase + 2u * p.q], w2),
        cds_mul(src[sbase + 3u * p.q], w3),
        cds_mul(src[sbase + 4u * p.q], w4),
        cds_mul(src[sbase + 5u * p.q], w5),
        cds_mul(src[sbase + 6u * p.q], w6),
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

kernel void stockham_r8_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    device const float4* twiddles [[buffer(2)]],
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
    float4 w1 = twiddles[tw_i];
    float4 w2 = twiddles[tw_i + 1u];
    float4 w3 = twiddles[tw_i + 2u];
    float4 w4 = twiddles[tw_i + 3u];
    float4 w5 = twiddles[tw_i + 4u];
    float4 w6 = twiddles[tw_i + 5u];
    float4 w7 = twiddles[tw_i + 6u];

    if (inv) {
        w1 = cds_conj(w1);
        w2 = cds_conj(w2);
        w3 = cds_conj(w3);
        w4 = cds_conj(w4);
        w5 = cds_conj(w5);
        w6 = cds_conj(w6);
        w7 = cds_conj(w7);
    }

    float4 out[8];
    bfly8_ds(
        src[sbase],
        cds_mul(src[sbase + p.q], w1),
        cds_mul(src[sbase + 2u * p.q], w2),
        cds_mul(src[sbase + 3u * p.q], w3),
        cds_mul(src[sbase + 4u * p.q], w4),
        cds_mul(src[sbase + 5u * p.q], w5),
        cds_mul(src[sbase + 6u * p.q], w6),
        cds_mul(src[sbase + 7u * p.q], w7),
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

kernel void scale_copy_ds(
    device const float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant ScaleCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }

    dst[gid] = cds_scale(src[gid], float2(p.scale_hi, p.scale_lo));
}
