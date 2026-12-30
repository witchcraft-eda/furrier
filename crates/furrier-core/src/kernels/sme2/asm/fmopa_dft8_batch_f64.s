// Apple Silicon SME2 FMOPA batched N=8 Complex<f64> DFT (SVL=512 bits).
// Dual-tile 16-transform fast path (za0/za1 + za2/za3) with L1d transposed staging to eliminate
// MOVA-vs-FMOPA ZA hazards, plus 8-transform tail path for arbitrary batch counts.
// x0: *const Sme2BatchDesc<f64>. Returns w0 = 1 on success, w0 = 0 on fallback.
.arch_extension sme
.arch_extension sme-f64f64
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f

    ldr x3, [x0, #16]
    cbz x3, 80f

    sub sp, sp, #2208
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]

    add x21, sp, #159
    and x21, x21, #-64

    ldr x1, [x0, #0]
    ldr x2, [x0, #8]
    lsl x2, x2, #4
    ldr x4, [x0, #24]
    ldr x5, [x0, #32]
    ldr x6, [x0, #40]
    ldr x7, [x0, #48]
    ldr x8, [x0, #56]

    mov x19, #8
    mov x20, #0

    smstart
    ptrue p0.d
    dup z31.d, x8

    // ---- 16-transform dual-tile main loop (za0/za1 = A, za2/za3 = B) ----
5:
    sub x9, x3, x20
    cmp x9, #16
    b.lo 50f

    mov x10, x1
    mov w12, #0
6:
    ld2d {z0.d, z1.d}, p0/z, [x10]
    mova za0h.d[w12, 0], p0/m, z0.d
    mova za1h.d[w12, 0], p0/m, z1.d
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 6b

    mov w12, #0
7:
    ld2d {z0.d, z1.d}, p0/z, [x10]
    mova za2h.d[w12, 0], p0/m, z0.d
    mova za3h.d[w12, 0], p0/m, z1.d
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 7b

    mov x14, x21
    mov w12, #0
8:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    mova z2.d, p0/m, za2v.d[w12, 0]
    mova z3.d, p0/m, za3v.d[w12, 0]
    st1d {z0.d}, p0, [x14]
    st1d {z1.d}, p0, [x14, #1, mul vl]
    st1d {z2.d}, p0, [x14, #2, mul vl]
    st1d {z3.d}, p0, [x14, #3, mul vl]
    add x14, x14, #256
    add w12, w12, #1
    cmp w12, #8
    b.ne 8b

    zero {za0.d, za1.d, za2.d, za3.d}
    mov x14, x21
    mov x10, x4
    mov x11, x5
    mov x22, #8
    cbnz x6, 15f

9:
    ld1d {z0.d}, p0/z, [x14]
    ld1d {z1.d}, p0/z, [x14, #1, mul vl]
    ld1d {z2.d}, p0/z, [x14, #2, mul vl]
    ld1d {z3.d}, p0/z, [x14, #3, mul vl]
    ld1d {z4.d}, p0/z, [x10]
    ld1d {z5.d}, p0/z, [x11]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmopa za0.d, p0/m, p0/m, z1.d, z5.d
    fmopa za1.d, p0/m, p0/m, z1.d, z4.d
    fmops za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z2.d, z4.d
    fmopa za2.d, p0/m, p0/m, z3.d, z5.d
    fmopa za3.d, p0/m, p0/m, z3.d, z4.d
    fmops za3.d, p0/m, p0/m, z2.d, z5.d
    add x14, x14, #256
    add x10, x10, #64
    add x11, x11, #64
    subs x22, x22, #1
    b.ne 9b
    b 18f

15:
    ld1d {z0.d}, p0/z, [x14]
    ld1d {z1.d}, p0/z, [x14, #1, mul vl]
    ld1d {z2.d}, p0/z, [x14, #2, mul vl]
    ld1d {z3.d}, p0/z, [x14, #3, mul vl]
    ld1d {z4.d}, p0/z, [x10]
    ld1d {z5.d}, p0/z, [x11]
    fmopa za0.d, p0/m, p0/m, z0.d, z4.d
    fmops za0.d, p0/m, p0/m, z1.d, z5.d
    fmopa za1.d, p0/m, p0/m, z1.d, z4.d
    fmopa za1.d, p0/m, p0/m, z0.d, z5.d
    fmopa za2.d, p0/m, p0/m, z2.d, z4.d
    fmops za2.d, p0/m, p0/m, z3.d, z5.d
    fmopa za3.d, p0/m, p0/m, z3.d, z4.d
    fmopa za3.d, p0/m, p0/m, z2.d, z5.d
    add x14, x14, #256
    add x10, x10, #64
    add x11, x11, #64
    subs x22, x22, #1
    b.ne 15b

18:
    mov x10, x1
    cbnz x7, 19f

    mov w12, #0
181:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 181b

    mov w12, #0
182:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 182b
    b 25f

19:
    mov w12, #0
191:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 191b

    mov w12, #0
192:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 192b

25:
    add x1, x1, x2, lsl #4
    add x20, x20, #16
    b 5b

    // ---- Remainder loop (1..15 transforms in <= 8-row tiles) ----
50:
    cmp x20, x3
    b.hs 70f

    sub x9, x3, x20
    cmp x9, x19
    csel x9, x9, x19, lo

    mov x10, x1
    mov w12, #0
51:
    ld2d {z0.d, z1.d}, p0/z, [x10]
    mova za0h.d[w12, 0], p0/m, z0.d
    mova za1h.d[w12, 0], p0/m, z1.d
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 51b

    mov x14, x21
    mov w12, #0
52:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    st1d {z0.d}, p0, [x14]
    st1d {z1.d}, p0, [x14, #1, mul vl]
    add x14, x14, #128
    add w12, w12, #1
    cmp w12, #8
    b.ne 52b

    zero {za0.d, za1.d}
    mov x14, x21
    mov x10, x4
    mov x11, x5
    mov x22, #8
    cbnz x6, 55f

53:
    ld1d {z0.d}, p0/z, [x14]
    ld1d {z1.d}, p0/z, [x14, #1, mul vl]
    ld1d {z2.d}, p0/z, [x10]
    ld1d {z3.d}, p0/z, [x11]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za0.d, p0/m, p0/m, z1.d, z3.d
    fmopa za1.d, p0/m, p0/m, z1.d, z2.d
    fmops za1.d, p0/m, p0/m, z0.d, z3.d
    add x14, x14, #128
    add x10, x10, #64
    add x11, x11, #64
    subs x22, x22, #1
    b.ne 53b
    b 58f

55:
    ld1d {z0.d}, p0/z, [x14]
    ld1d {z1.d}, p0/z, [x14, #1, mul vl]
    ld1d {z2.d}, p0/z, [x10]
    ld1d {z3.d}, p0/z, [x11]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmops za0.d, p0/m, p0/m, z1.d, z3.d
    fmopa za1.d, p0/m, p0/m, z1.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z3.d
    add x14, x14, #128
    add x10, x10, #64
    add x11, x11, #64
    subs x22, x22, #1
    b.ne 55b

58:
    mov x10, x1
    mov w12, #0
    cbnz x7, 59f

581:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 581b
    b 60f

59:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 59b

60:
    add x1, x1, x2, lsl #3
    add x20, x20, #8
    b 50b

70:
    smstop
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    ldp x21, x22, [sp, #80]
    add sp, sp, #2208
80:
    mov w0, #1
    ret
90:
    mov w0, #0
    ret
