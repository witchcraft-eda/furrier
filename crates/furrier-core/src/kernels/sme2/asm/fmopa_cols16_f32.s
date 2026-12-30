// Apple Silicon SME2 FMOPA direct zero-transpose N=16 Complex<f32> column DFT (16 cols/strip).
// Supports optional fused inter-factor twiddle multiply (tw_re != null) and/or output scaling.
// x0: *const Sme2ColsDesc<f32>. Returns w0 = 1 on success, w0 = 0 on fallback.
.arch_extension sme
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
    lsl x2, x2, #3
    ldr x4, [x0, #24]
    ldr x5, [x0, #32]
    ldr x21, [x0, #40]
    ldr x22, [x0, #48]
    ldr x23, [x0, #56]
    lsl x23, x23, #2
    ldr x6, [x0, #64]
    ldr x7, [x0, #72]
    ldr w8, [x0, #80]

    mov x19, #16
    mov x20, #0

    smstart
    ptrue p0.s
    dup z31.s, w8

10:
    sub x9, x3, x20
    cmp x9, x19
    csel x9, x9, x19, lo
    whilelo p1.s, xzr, x9

    zero {za0.s, za1.s}
    add x10, x1, x20, lsl #3
    mov x11, x4
    mov x14, x5
    mov x24, #16
    cbnz x6, 20f

11:
    ld2w {z0.s, z1.s}, p1/z, [x10]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    fmopa za0.s, p0/m, p0/m, z3.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    fmops za1.s, p0/m, p0/m, z3.s, z0.s
    add x10, x10, x2
    add x11, x11, #64
    add x14, x14, #64
    subs x24, x24, #1
    b.ne 11b
    b 30f

20:
    ld2w {z0.s, z1.s}, p1/z, [x10]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    fmops za0.s, p0/m, p0/m, z3.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    fmopa za1.s, p0/m, p0/m, z3.s, z0.s
    add x10, x10, x2
    add x11, x11, #64
    add x14, x14, #64
    subs x24, x24, #1
    b.ne 20b

30:
    add x10, x1, x20, lsl #3
    mov w12, #0
    cbnz x21, 35f
    cbnz x7, 32f

31:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    st2w {z0.s, z1.s}, p1, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 31b
    b 40f

32:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st2w {z0.s, z1.s}, p1, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 32b
    b 40f

35:
    // Fused inter-factor twiddle multiply: tw[k, c0..c0+16], conjugated if inverse != 0.
    add x11, x21, x20, lsl #2
    add x14, x22, x20, lsl #2
36:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    ld1w {z2.s}, p1/z, [x11]
    ld1w {z3.s}, p1/z, [x14]
    cbz x6, 37f
    fneg z3.s, p0/m, z3.s
37:
    fmul z4.s, z0.s, z2.s
    fmls z4.s, p0/m, z1.s, z3.s
    fmul z5.s, z1.s, z2.s
    fmla z5.s, p0/m, z0.s, z3.s
    cbz x7, 38f
    fmul z4.s, z4.s, z31.s
    fmul z5.s, z5.s, z31.s
38:
    st2w {z4.s, z5.s}, p1, [x10]
    add x10, x10, x2
    add x11, x11, x23
    add x14, x14, x23
    add w12, w12, #1
    cmp w12, #16
    b.ne 36b

40:
    add x20, x20, #16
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
