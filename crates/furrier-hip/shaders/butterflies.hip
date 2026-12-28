// ---- Constant W_512 lookup (covers W_16, W_32, W_64, W_128, W_256, W_512 in registers) ----
__device__ __forceinline__ Cplx tw512(unsigned int k, bool inv) {
    Cplx z = TW512_TBL[k & 255u];
    if ((k & 256u) != 0u) { z = c_neg(z); }
    return inv ? c_conj(z) : z;
}

__device__ __forceinline__ Cplx tw256(unsigned int k, bool inv) {
    return tw512(k << 1, inv);
}

// ---- Mixed-radix register-blocked butterfly helpers (radices 2, 3, 4, 5, 7, 8) ----

__device__ __forceinline__ void bfly2(Cplx v0, Cplx v1, Cplx* out) {
    out[0] = c_add(v0, v1);
    out[1] = c_sub(v0, v1);
}

__device__ __forceinline__ void bfly3(Cplx v0, Cplx v1, Cplx v2, bool inv, Cplx* out) {
    Cplx t1 = c_add(v1, v2);
    Cplx t2 = c_sub(v1, v2);
    RealT s_abs = r_from_ds_const(8.660253882408142e-01f, 1.554362441712113e-08f, 0.86602540378443864676372317075293618);
    RealT s = inv ? s_abs : r_neg(s_abs);
    RealT half_v = r_from_ds_const(0.5f, 0.0f, 0.5);
    Cplx m1 = c_sub(v0, c_scale(t1, half_v));
    Cplx st2 = c_scale(t2, s);
    Cplx m2 = c_mul_i(st2);
    out[0] = c_add(v0, t1);
    out[1] = c_add(m1, m2);
    out[2] = c_sub(m1, m2);
}

__device__ __forceinline__ void bfly4(Cplx v0, Cplx v1, Cplx v2, Cplx v3, bool inv, Cplx* out) {
    Cplx t0 = c_add(v0, v2);
    Cplx t1 = c_sub(v0, v2);
    Cplx t2 = c_add(v1, v3);
    Cplx t3 = c_sub(v1, v3);
    Cplx rot = inv ? c_mul_i(t3) : c_mul_neg_i(t3);
    out[0] = c_add(t0, t2);
    out[1] = c_add(t1, rot);
    out[2] = c_sub(t0, t2);
    out[3] = c_sub(t1, rot);
}

// 2x-ILP interleaved radix-4 butterfly: processes two independent butterflies (a, b) in lockstep
// inside one straight-line basic block so RDNA 4 pairs ds_float2 ops into 1-cycle VOPD v_dual_*!
__device__ __forceinline__ void bfly4_x2(
    Cplx a0, Cplx a1, Cplx a2, Cplx a3,
    Cplx b0, Cplx b1, Cplx b2, Cplx b3,
    bool inv, Cplx* out_a, Cplx* out_b)
{
    Cplx at0 = c_add(a0, a2);
    Cplx bt0 = c_add(b0, b2);
    Cplx at1 = c_sub(a0, a2);
    Cplx bt1 = c_sub(b0, b2);
    Cplx at2 = c_add(a1, a3);
    Cplx bt2 = c_add(b1, b3);
    Cplx at3 = c_sub(a1, a3);
    Cplx bt3 = c_sub(b1, b3);
    Cplx arot = inv ? c_mul_i(at3) : c_mul_neg_i(at3);
    Cplx brot = inv ? c_mul_i(bt3) : c_mul_neg_i(bt3);
    out_a[0] = c_add(at0, at2);
    out_b[0] = c_add(bt0, bt2);
    out_a[1] = c_add(at1, arot);
    out_b[1] = c_add(bt1, brot);
    out_a[2] = c_sub(at0, at2);
    out_b[2] = c_sub(bt0, bt2);
    out_a[3] = c_sub(at1, arot);
    out_b[3] = c_sub(bt1, brot);
}

__device__ __forceinline__ void bfly5(
    Cplx v0, Cplx v1, Cplx v2, Cplx v3, Cplx v4,
    bool inv, Cplx* out)
{
    Cplx t1 = c_add(v1, v4);
    Cplx t2 = c_add(v2, v3);
    Cplx t3 = c_sub(v1, v4);
    Cplx t4 = c_sub(v2, v3);
    RealT c1 = r_from_ds_const(3.0901700258255005e-01f, -8.20760261428946e-09f, 0.30901699437494742410229341718281906);
    RealT c2 = r_from_ds_const(-8.0901700258255005e-01f, 8.20760261428946e-09f, -0.80901699437494742410229341718281906);
    RealT s1_abs = r_from_ds_const(9.510565400123596e-01f, -2.37172060418276e-08f, 0.95105651629515357211643933337938214);
    RealT s2_abs = r_from_ds_const(5.877852439880371e-01f, 8.30443597517549e-09f, 0.58778525229247312916870595463907277);
    RealT s1 = inv ? s1_abs : r_neg(s1_abs);
    RealT s2 = inv ? s2_abs : r_neg(s2_abs);

    Cplx r1 = c_add(v0, c_add(c_scale(t1, c1), c_scale(t2, c2)));
    Cplx r2 = c_add(v0, c_add(c_scale(t1, c2), c_scale(t2, c1)));
    Cplx u1 = c_add(c_scale(t3, s1), c_scale(t4, s2));
    Cplx u2 = c_sub(c_scale(t3, s2), c_scale(t4, s1));
    Cplx i1 = c_mul_i(u1);
    Cplx i2 = c_mul_i(u2);

    out[0] = c_add(v0, c_add(t1, t2));
    out[1] = c_add(r1, i1);
    out[4] = c_sub(r1, i1);
    out[2] = c_add(r2, i2);
    out[3] = c_sub(r2, i2);
}

__device__ __forceinline__ void bfly7(
    Cplx v0, Cplx v1, Cplx v2, Cplx v3, Cplx v4, Cplx v5, Cplx v6,
    bool inv, Cplx* out)
{
    Cplx t1 = c_add(v1, v6);
    Cplx t2 = c_add(v2, v5);
    Cplx t3 = c_add(v3, v4);
    Cplx d1 = c_sub(v1, v6);
    Cplx d2 = c_sub(v2, v5);
    Cplx d3 = c_sub(v3, v4);

    RealT c1 = r_from_ds_const(6.23489797115325928e-01f, 4.74340744460732822e-09f, 0.62348980185873353052500488400423981);
    RealT c2 = r_from_ds_const(-2.22520932551986694e-01f, -1.40111566793166276e-09f, -0.22252093395631440428890256449679476);
    RealT c3 = r_from_ds_const(-9.00968849658966064e-01f, -1.82434529705233217e-08f, -0.90096886790241912623610231950744505);
    RealT s1_abs = r_from_ds_const(7.81831502914428711e-01f, -2.04463983521918635e-08f, 0.78183148246802980870844452667405775);
    RealT s2_abs = r_from_ds_const(9.74927902221679688e-01f, 9.96014382081966687e-09f, 0.97492791218182360701813168299393122);
    RealT s3_abs = r_from_ds_const(4.33883726596832275e-01f, 1.25207257894999202e-08f, 0.43388373911755812047576833284835875);
    RealT s1 = inv ? s1_abs : r_neg(s1_abs);
    RealT s2 = inv ? s2_abs : r_neg(s2_abs);
    RealT s3 = inv ? s3_abs : r_neg(s3_abs);

    Cplx r1 = c_add(v0, c_add(c_add(c_scale(t1, c1), c_scale(t2, c2)), c_scale(t3, c3)));
    Cplx r2 = c_add(v0, c_add(c_add(c_scale(t1, c2), c_scale(t2, c3)), c_scale(t3, c1)));
    Cplx r3 = c_add(v0, c_add(c_add(c_scale(t1, c3), c_scale(t2, c1)), c_scale(t3, c2)));
    Cplx u1 = c_add(c_add(c_scale(d1, s1), c_scale(d2, s2)), c_scale(d3, s3));
    Cplx u2 = c_sub(c_sub(c_scale(d1, s2), c_scale(d2, s3)), c_scale(d3, s1));
    Cplx u3 = c_add(c_sub(c_scale(d1, s3), c_scale(d2, s1)), c_scale(d3, s2));
    Cplx i1 = c_mul_i(u1);
    Cplx i2 = c_mul_i(u2);
    Cplx i3 = c_mul_i(u3);

    out[0] = c_add(v0, c_add(c_add(t1, t2), t3));
    out[1] = c_add(r1, i1);
    out[6] = c_sub(r1, i1);
    out[2] = c_add(r2, i2);
    out[5] = c_sub(r2, i2);
    out[3] = c_add(r3, i3);
    out[4] = c_sub(r3, i3);
}

__device__ __forceinline__ void bfly8(
    Cplx v0, Cplx v1, Cplx v2, Cplx v3, Cplx v4, Cplx v5, Cplx v6, Cplx v7,
    bool inv, Cplx* out)
{
    RealT sqrt1_2 = r_from_ds_const(7.07106769084930420e-01f, 1.21016174858823433e-08f, 0.70710678118654752440084436210484904);
    Cplx e[4];
    Cplx o[4];
    bfly4_x2(v0, v2, v4, v6, v1, v3, v5, v7, inv, e, o);

    RealT o1r = c_re(o[1]);
    RealT o1i = c_im(o[1]);
    RealT o1_sum = r_add(o1r, o1i);
    RealT o1_diff = r_sub(o1r, o1i);
    Cplx u1 = c_make(
        r_mul(inv ? o1_diff : o1_sum, sqrt1_2),
        r_mul(inv ? o1_sum : r_neg(o1_diff), sqrt1_2));

    Cplx u2 = inv ? c_mul_i(o[2]) : c_mul_neg_i(o[2]);

    RealT o3r = c_re(o[3]);
    RealT o3i = c_im(o[3]);
    RealT o3_sum = r_add(o3r, o3i);
    RealT o3_diff = r_sub(o3r, o3i);
    RealT neg_o3_sum = r_neg(o3_sum);
    Cplx u3 = c_make(
        r_mul(inv ? neg_o3_sum : r_neg(o3_diff), sqrt1_2),
        r_mul(inv ? o3_diff : neg_o3_sum, sqrt1_2));

    out[0] = c_add(e[0], o[0]);
    out[4] = c_sub(e[0], o[0]);
    out[1] = c_add(e[1], u1);
    out[5] = c_sub(e[1], u1);
    out[2] = c_add(e[2], u2);
    out[6] = c_sub(e[2], u2);
    out[3] = c_add(e[3], u3);
    out[7] = c_sub(e[3], u3);
}

#ifdef FURRIER_IS_F32
__device__ __forceinline__ void bfly16(Cplx* v, bool inv) {
    Cplx t0[4], t1[4], t2[4], t3[4];
    bfly4(v[0], v[4], v[8],  v[12], inv, t0);
    bfly4(v[1], v[5], v[9],  v[13], inv, t1);
    bfly4(v[2], v[6], v[10], v[14], inv, t2);
    bfly4(v[3], v[7], v[11], v[15], inv, t3);

    const float c8 = 0.9238795325112867f;
    const float s8 = inv ? 0.3826834323650898f : -0.3826834323650898f;
    const float c3 = 0.3826834323650898f;
    const float s3 = inv ? 0.9238795325112867f : -0.9238795325112867f;
    const float sq = 0.7071067811865475f;
    const float sq_i = inv ? sq : -sq;

    const Cplx w1 = make_float2(c8, s8);
    const Cplx w2 = make_float2(sq, sq_i);
    const Cplx w3 = make_float2(c3, s3);
    const Cplx w6 = make_float2(-sq, sq_i);
    const Cplx w9 = make_float2(-c8, -s8);

    t1[1] = c_mul(t1[1], w1);
    t2[1] = c_mul(t2[1], w2);
    t3[1] = c_mul(t3[1], w3);

    t1[2] = c_mul(t1[2], w2);
    t2[2] = inv ? c_mul_i(t2[2]) : c_mul_neg_i(t2[2]);
    t3[2] = c_mul(t3[2], w6);

    t1[3] = c_mul(t1[3], w3);
    t2[3] = c_mul(t2[3], w6);
    t3[3] = c_mul(t3[3], w9);

    Cplx r[4];
    bfly4(t0[0], t1[0], t2[0], t3[0], inv, r);
    v[0] = r[0]; v[4] = r[1]; v[8]  = r[2]; v[12] = r[3];
    bfly4(t0[1], t1[1], t2[1], t3[1], inv, r);
    v[1] = r[0]; v[5] = r[1]; v[9]  = r[2]; v[13] = r[3];
    bfly4(t0[2], t1[2], t2[2], t3[2], inv, r);
    v[2] = r[0]; v[6] = r[1]; v[10] = r[2]; v[14] = r[3];
    bfly4(t0[3], t1[3], t2[3], t3[3], inv, r);
    v[3] = r[0]; v[7] = r[1]; v[11] = r[2]; v[15] = r[3];
}
#endif
