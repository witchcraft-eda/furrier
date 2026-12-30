// Apple Silicon SME2 FMOPA direct zero-transpose N=16 Complex<f64> column DFT (8 cols/strip).
// Uses za0..za3 (za0/za1 for rows 0..8, za2/za3 for rows 8..16), zero stack spills.
// x0: *const Sme2ColsDesc<f64>. Returns w0 = 1 on success, w0 = 0 on fallback.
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

    sub sp, sp, #112
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    stp x23, x24, [sp, #96]

    ldr x1, [x0, #0]
    ldr x2, [x0, #8]
    lsl x2, x2, #4
    ldr x4, [x0, #24]
    ldr x5, [x0, #32]
    ldr x21, [x0, #40]
    ldr x22, [x0, #48]
    ldr x23, [x0, #56]
    lsl x23, x23, #3
    ldr x6, [x0, #64]
    ldr x7, [x0, #72]
    ldr x8, [x0, #80]

    mov x19, #8
    mov x20, #0

    smstart
    ptrue p0.d
    dup z31.d, x8

10:
    sub x9, x3, x20
    cmp x9, x19
    csel x9, x9, x19, lo
    whilelo p1.d, xzr, x9

    zero {za0.d, za1.d, za2.d, za3.d}
    add x10, x1, x20, lsl #4
    mov x11, x4
    mov x14, x5
    mov x24, #16
    cbnz x6, 20f

11:
    ld2d {z0.d, z1.d}, p1/z, [x10]
    ld1d {z2.d}, p0/z, [x11]
    ld1d {z3.d}, p0/z, [x11, #1, mul vl]
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z2.d, z0.d
    fmopa za0.d, p0/m, p0/m, z4.d, z1.d
    fmopa za1.d, p0/m, p0/m, z2.d, z1.d
    fmops za1.d, p0/m, p0/m, z4.d, z0.d
    fmopa za2.d, p0/m, p0/m, z3.d, z0.d
    fmopa za2.d, p0/m, p0/m, z5.d, z1.d
    fmopa za3.d, p0/m, p0/m, z3.d, z1.d
    fmops za3.d, p0/m, p0/m, z5.d, z0.d
    add x10, x10, x2
    add x11, x11, #128
    add x14, x14, #128
    subs x24, x24, #1
    b.ne 11b
    b 30f

20:
    ld2d {z0.d, z1.d}, p1/z, [x10]
    ld1d {z2.d}, p0/z, [x11]
    ld1d {z3.d}, p0/z, [x11, #1, mul vl]
    ld1d {z4.d}, p0/z, [x14]
    ld1d {z5.d}, p0/z, [x14, #1, mul vl]
    fmopa za0.d, p0/m, p0/m, z2.d, z0.d
    fmops za0.d, p0/m, p0/m, z4.d, z1.d
    fmopa za1.d, p0/m, p0/m, z2.d, z1.d
    fmopa za1.d, p0/m, p0/m, z4.d, z0.d
    fmopa za2.d, p0/m, p0/m, z3.d, z0.d
    fmops za2.d, p0/m, p0/m, z5.d, z1.d
    fmopa za3.d, p0/m, p0/m, z3.d, z1.d
    fmopa za3.d, p0/m, p0/m, z5.d, z0.d
    add x10, x10, x2
    add x11, x11, #128
    add x14, x14, #128
    subs x24, x24, #1
    b.ne 20b

30:
    add x10, x1, x20, lsl #4
    cbnz x21, 35f
    cbnz x7, 32f

    mov w12, #0
31:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    st2d {z0.d, z1.d}, p1, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 31b

    mov w12, #0
311:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    st2d {z0.d, z1.d}, p1, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 311b
    b 40f

32:
    mov w12, #0
321:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st2d {z0.d, z1.d}, p1, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 321b

    mov w12, #0
322:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st2d {z0.d, z1.d}, p1, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #8
    b.ne 322b
    b 40f

35:
    add x11, x21, x20, lsl #3
    add x14, x22, x20, lsl #3
    mov w12, #0
36:
    mova z0.d, p0/m, za0h.d[w12, 0]
    mova z1.d, p0/m, za1h.d[w12, 0]
    ld1d {z2.d}, p1/z, [x11]
    ld1d {z3.d}, p1/z, [x14]
    cbz x6, 361f
    fneg z3.d, p0/m, z3.d
361:
    fmul z4.d, z0.d, z2.d
    fmls z4.d, p0/m, z1.d, z3.d
    fmul z5.d, z1.d, z2.d
    fmla z5.d, p0/m, z0.d, z3.d
    cbz x7, 362f
    fmul z4.d, z4.d, z31.d
    fmul z5.d, z5.d, z31.d
362:
    st2d {z4.d, z5.d}, p1, [x10]
    add x10, x10, x2
    add x11, x11, x23
    add x14, x14, x23
    add w12, w12, #1
    cmp w12, #8
    b.ne 36b

    mov w12, #0
37:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    ld1d {z2.d}, p1/z, [x11]
    ld1d {z3.d}, p1/z, [x14]
    cbz x6, 371f
    fneg z3.d, p0/m, z3.d
371:
    fmul z4.d, z0.d, z2.d
    fmls z4.d, p0/m, z1.d, z3.d
    fmul z5.d, z1.d, z2.d
    fmla z5.d, p0/m, z0.d, z3.d
    cbz x7, 372f
    fmul z4.d, z4.d, z31.d
    fmul z5.d, z5.d, z31.d
372:
    st2d {z4.d, z5.d}, p1, [x10]
    add x10, x10, x2
    add x11, x11, x23
    add x14, x14, x23
    add w12, w12, #1
    cmp w12, #8
    b.ne 37b

40:
    add x20, x20, #8
    cmp x20, x3
    b.lo 10b

    smstop
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    ldp x21, x22, [sp, #80]
    ldp x23, x24, [sp, #96]
    add sp, sp, #112
80:
    mov w0, #1
    ret
90:
    mov w0, #0
    ret
