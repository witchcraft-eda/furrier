// Apple Silicon SME2 single-smstart/smstop fused 16x16 in-ZA 2D Complex<f32> FFT.
// Zero scratch, zero memory transpose: col-DFT16 -> za0/za1 -> row-DFT16 via za0v/za1v -> za2/za3.
// x0: data (*mut Complex<f32>), x1: w16_cos (*const f32), x2: w16_sin (*const f32),
// x3: flags (bit 0 = inverse, bit 1 = apply_scale), w4: scale_bits (u32).
.arch_extension sme
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f

    sub sp, sp, #64
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]

    smstart
    ptrue p0.s
    dup z31.s, w4

    zero {za}
    mov x10, x0
    mov x11, x1
    mov x14, x2
    mov x16, #16
    tbnz x3, #0, 20f

    // Forward Pass 1: column DFT16 -> za0[k1, i2], za1[k1, i2]
11:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    fmopa za0.s, p0/m, p0/m, z3.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    fmops za1.s, p0/m, p0/m, z3.s, z0.s
    add x10, x10, #128
    add x11, x11, #64
    add x14, x14, #64
    subs x16, x16, #1
    b.ne 11b

    // Forward Pass 2: row DFT16 reading za0v/za1v -> za2[k1, k2], za3[k1, k2]
    mov x11, x1
    mov x14, x2
    mov w12, #0
12:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za2.s, p0/m, p0/m, z0.s, z2.s
    fmopa za2.s, p0/m, p0/m, z1.s, z3.s
    fmopa za3.s, p0/m, p0/m, z1.s, z2.s
    fmops za3.s, p0/m, p0/m, z0.s, z3.s
    add x11, x11, #64
    add x14, x14, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 12b
    b 30f

    // Inverse Pass 1
20:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    fmops za0.s, p0/m, p0/m, z3.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    fmopa za1.s, p0/m, p0/m, z3.s, z0.s
    add x10, x10, #128
    add x11, x11, #64
    add x14, x14, #64
    subs x16, x16, #1
    b.ne 20b

    // Inverse Pass 2
    mov x11, x1
    mov x14, x2
    mov w12, #0
21:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za2.s, p0/m, p0/m, z0.s, z2.s
    fmops za2.s, p0/m, p0/m, z1.s, z3.s
    fmopa za3.s, p0/m, p0/m, z1.s, z2.s
    fmopa za3.s, p0/m, p0/m, z0.s, z3.s
    add x11, x11, #64
    add x14, x14, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 21b

30:
    mov x10, x0
    mov w12, #0
    tbnz x3, #1, 32f

31:
    mova z0.s, p0/m, za2h.s[w12, 0]
    mova z1.s, p0/m, za3h.s[w12, 0]
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 31b
    b 40f

32:
    mova z0.s, p0/m, za2h.s[w12, 0]
    mova z1.s, p0/m, za3h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 32b

40:
    smstop
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    add sp, sp, #64
    mov w0, #1
    ret
90:
    mov w0, #0
    ret
