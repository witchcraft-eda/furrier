// Apple Silicon SME2 FMOPA batched N=16 Complex<f64> DFT (SVL=512 bits, 8 transforms/tile).
// Uses all 8 ZA.d tiles with zero stack spills: za4..za7 hold X_lo/X_hi, za0..za3 accumulate Y.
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

    sub sp, sp, #80
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]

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

10:
    sub x9, x3, x20
    cmp x9, x19
    csel x9, x9, x19, lo

    // Load X_lo (0..8) into za4h/za5h and X_hi (8..16) into za6h/za7h.
    mov x10, x1
    mov w12, #0
11:
    ld2d {z0.d, z1.d}, p0/z, [x10]
    add x17, x10, #128
    ld2d {z2.d, z3.d}, p0/z, [x17]
    mova za4h.d[w12, 0], p0/m, z0.d
    mova za5h.d[w12, 0], p0/m, z1.d
    mova za6h.d[w12, 0], p0/m, z2.d
    mova za7h.d[w12, 0], p0/m, z3.d
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 11b

    zero {za0.d, za1.d, za2.d, za3.d}
    mov x10, x4
    mov x11, x5
    mov w12, #0
    cbnz x6, 20f

    // Forward n = 0..8
12:
    mova z0.d, p0/m, za4v.d[w12, 0]
    mova z1.d, p0/m, za5v.d[w12, 0]
    ld1d {z2.d}, p0/z, [x10]
    ld1d {z3.d}, p0/z, [x10, #1, mul vl]
    ld1d {z4.d}, p0/z, [x11]
    ld1d {z5.d}, p0/z, [x11, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za0.d, p0/m, p0/m, z1.d, z4.d
    fmopa za1.d, p0/m, p0/m, z1.d, z2.d
    fmops za1.d, p0/m, p0/m, z0.d, z4.d
    fmopa za2.d, p0/m, p0/m, z0.d, z3.d
    fmopa za2.d, p0/m, p0/m, z1.d, z5.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
    fmops za3.d, p0/m, p0/m, z0.d, z5.d
    add x10, x10, #128
    add x11, x11, #128
    add w12, w12, #1
    cmp w12, #8
    b.ne 12b

    // Forward n = 8..16
    mov w12, #0
13:
    mova z0.d, p0/m, za6v.d[w12, 0]
    mova z1.d, p0/m, za7v.d[w12, 0]
    ld1d {z2.d}, p0/z, [x10]
    ld1d {z3.d}, p0/z, [x10, #1, mul vl]
    ld1d {z4.d}, p0/z, [x11]
    ld1d {z5.d}, p0/z, [x11, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmopa za0.d, p0/m, p0/m, z1.d, z4.d
    fmopa za1.d, p0/m, p0/m, z1.d, z2.d
    fmops za1.d, p0/m, p0/m, z0.d, z4.d
    fmopa za2.d, p0/m, p0/m, z0.d, z3.d
    fmopa za2.d, p0/m, p0/m, z1.d, z5.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
    fmops za3.d, p0/m, p0/m, z0.d, z5.d
    add x10, x10, #128
    add x11, x11, #128
    add w12, w12, #1
    cmp w12, #8
    b.ne 13b
    b 30f

    // Inverse n = 0..8
20:
    mova z0.d, p0/m, za4v.d[w12, 0]
    mova z1.d, p0/m, za5v.d[w12, 0]
    ld1d {z2.d}, p0/z, [x10]
    ld1d {z3.d}, p0/z, [x10, #1, mul vl]
    ld1d {z4.d}, p0/z, [x11]
    ld1d {z5.d}, p0/z, [x11, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmops za0.d, p0/m, p0/m, z1.d, z4.d
    fmopa za1.d, p0/m, p0/m, z1.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z4.d
    fmopa za2.d, p0/m, p0/m, z0.d, z3.d
    fmops za2.d, p0/m, p0/m, z1.d, z5.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
    fmopa za3.d, p0/m, p0/m, z0.d, z5.d
    add x10, x10, #128
    add x11, x11, #128
    add w12, w12, #1
    cmp w12, #8
    b.ne 20b

    // Inverse n = 8..16
    mov w12, #0
21:
    mova z0.d, p0/m, za6v.d[w12, 0]
    mova z1.d, p0/m, za7v.d[w12, 0]
    ld1d {z2.d}, p0/z, [x10]
    ld1d {z3.d}, p0/z, [x10, #1, mul vl]
    ld1d {z4.d}, p0/z, [x11]
    ld1d {z5.d}, p0/z, [x11, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z0.d, z2.d
    fmops za0.d, p0/m, p0/m, z1.d, z4.d
    fmopa za1.d, p0/m, p0/m, z1.d, z2.d
    fmopa za1.d, p0/m, p0/m, z0.d, z4.d
    fmopa za2.d, p0/m, p0/m, z0.d, z3.d
    fmops za2.d, p0/m, p0/m, z1.d, z5.d
    fmopa za3.d, p0/m, p0/m, z1.d, z3.d
    fmopa za3.d, p0/m, p0/m, z0.d, z5.d
    add x10, x10, #128
    add x11, x11, #128
    add w12, w12, #1
    cmp w12, #8
    b.ne 21b

30:
    mov x10, x1
    mov w12, #0
    cbnz x7, 32f

31:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    st2d {z0.d, z1.d}, p0, [x10]
    add x17, x10, #128
    st2d {z2.d, z3.d}, p0, [x17]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 31b
    b 40f

32:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    mova z2.d, p0/m, za2h.d[w12, 0]
    mova z3.d, p0/m, za3h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    fmul z2.d, z2.d, z31.d
    fmul z3.d, z3.d, z31.d
    st2d {z0.d, z1.d}, p0, [x10]
    add x17, x10, #128
    st2d {z2.d, z3.d}, p0, [x17]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 32b

40:
    add x1, x1, x2, lsl #3
    add x20, x20, #8
    cmp x20, x3
    b.lo 10b

    smstop
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    add sp, sp, #80
80:
    mov w0, #1
    ret
90:
    mov w0, #0
    ret
