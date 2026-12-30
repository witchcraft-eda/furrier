// Apple Silicon SME2 FMOPA batched N=32 Complex<f32> DFT (SVL=512 bits, 16 transforms/tile).
// Uses a 64-byte-aligned 4 KiB on-stack L1d buffer for transposed input columns so all 4 ZA.s
// tiles accumulate Y_lo (za0/za1) and Y_hi (za2/za3) simultaneously.
// x0: *const Sme2BatchDesc<f32>. Returns w0 = 1 on success, w0 = 0 on fallback.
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

    sub sp, sp, #4096
    sub sp, sp, #160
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
    lsl x2, x2, #3
    ldr x4, [x0, #24]
    ldr x5, [x0, #32]
    ldr x6, [x0, #40]
    ldr x7, [x0, #48]
    ldr w8, [x0, #56]

    mov x19, #16
    mov x20, #0

    smstart
    ptrue p0.s
    dup z31.s, w8

10:
    sub x9, x3, x20
    cmp x9, x19
    csel x9, x9, x19, lo

    // Transpose left half (n = 0..16) of tb rows into stack[0..2048].
    mov x10, x1
    mov w12, #0
11:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    mova za0h.s[w12, 0], p0/m, z0.s
    mova za1h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 11b

    mov x14, x21
    mov w12, #0
12:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    st1w {z0.s}, p0, [x14]
    st1w {z1.s}, p0, [x14, #1, mul vl]
    add x14, x14, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 12b

    // Transpose right half (n = 16..32) of tb rows into stack[2048..4096].
    add x10, x1, #128
    mov w12, #0
13:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    mova za0h.s[w12, 0], p0/m, z0.s
    mova za1h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 13b

    mov w12, #0
14:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    st1w {z0.s}, p0, [x14]
    st1w {z1.s}, p0, [x14, #1, mul vl]
    add x14, x14, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 14b

    zero {za}
    mov x14, x21
    mov x10, x4
    mov x11, x5
    mov x22, #32
    cbnz x6, 20f

15:
    ld1w {z0.s}, p0/z, [x14]
    ld1w {z1.s}, p0/z, [x14, #1, mul vl]
    ld1w {z2.s}, p0/z, [x10]
    ld1w {z3.s}, p0/z, [x10, #1, mul vl]
    ld1w {z4.s}, p0/z, [x11]
    ld1w {z5.s}, p0/z, [x11, #1, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa za0.s, p0/m, p0/m, z1.s, z4.s
    fmopa za1.s, p0/m, p0/m, z1.s, z2.s
    fmops za1.s, p0/m, p0/m, z0.s, z4.s
    fmopa za2.s, p0/m, p0/m, z0.s, z3.s
    fmopa za2.s, p0/m, p0/m, z1.s, z5.s
    fmopa za3.s, p0/m, p0/m, z1.s, z3.s
    fmops za3.s, p0/m, p0/m, z0.s, z5.s
    add x14, x14, #128
    add x10, x10, #128
    add x11, x11, #128
    subs x22, x22, #1
    b.ne 15b
    b 30f

20:
    ld1w {z0.s}, p0/z, [x14]
    ld1w {z1.s}, p0/z, [x14, #1, mul vl]
    ld1w {z2.s}, p0/z, [x10]
    ld1w {z3.s}, p0/z, [x10, #1, mul vl]
    ld1w {z4.s}, p0/z, [x11]
    ld1w {z5.s}, p0/z, [x11, #1, mul vl]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmops za0.s, p0/m, p0/m, z1.s, z4.s
    fmopa za1.s, p0/m, p0/m, z1.s, z2.s
    fmopa za1.s, p0/m, p0/m, z0.s, z4.s
    fmopa za2.s, p0/m, p0/m, z0.s, z3.s
    fmops za2.s, p0/m, p0/m, z1.s, z5.s
    fmopa za3.s, p0/m, p0/m, z1.s, z3.s
    fmopa za3.s, p0/m, p0/m, z0.s, z5.s
    add x14, x14, #128
    add x10, x10, #128
    add x11, x11, #128
    subs x22, x22, #1
    b.ne 20b

30:
    mov x10, x1
    mov w12, #0
    cbnz x7, 32f

31:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    mova z2.s, p0/m, za2h.s[w12, 0]
    mova z3.s, p0/m, za3h.s[w12, 0]
    st2w {z0.s, z1.s}, p0, [x10]
    add x17, x10, #128
    st2w {z2.s, z3.s}, p0, [x17]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 31b
    b 40f

32:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    mova z2.s, p0/m, za2h.s[w12, 0]
    mova z3.s, p0/m, za3h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    fmul z2.s, z2.s, z31.s
    fmul z3.s, z3.s, z31.s
    st2w {z0.s, z1.s}, p0, [x10]
    add x17, x10, #128
    st2w {z2.s, z3.s}, p0, [x17]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 32b

40:
    add x1, x1, x2, lsl #4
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
    add sp, sp, #160
    add sp, sp, #4096
80:
    mov w0, #1
    ret
90:
    mov w0, #0
    ret
