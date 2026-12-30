// Apple Silicon SME2 single-smstart/smstop fused 8x8 in-ZA 2D Complex<f64> FFT.
// Zero scratch, zero memory transpose: col-DFT8 -> za0/za1 -> row-DFT8 via za0v/za1v -> za2/za3.
// x0: data (*mut Complex<f64>), x1: w8_cos (*const f64), x2: w8_sin (*const f64),
// x3: flags (bit 0 = inverse, bit 1 = apply_scale), x4: scale_bits (u64).
.arch_extension sme
.arch_extension sme-f64f64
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
    ptrue p0.d
    dup z31.d, x4

    zero {za0.d, za1.d, za2.d, za3.d}
    mov x10, x0
    mov x11, x1
    mov x14, x2
    mov x16, #8
    tbnz x3, #0, 20f

11:
    ld2d {z0.d, z1.d}, p0/z, [x10]
    ld1d {z2.d}, p0/z, [x11]
    ld1d {z3.d}, p0/z, [x14]
    fmopa za0.d, p0/m, p0/m, z2.d, z0.d
    fmopa za0.d, p0/m, p0/m, z3.d, z1.d
    fmopa za1.d, p0/m, p0/m, z2.d, z1.d
    fmops za1.d, p0/m, p0/m, z3.d, z0.d
    add x10, x10, #128
    add x11, x11, #64
    add x14, x14, #64
    subs x16, x16, #1
    b.ne 11b

    mov x11, x1
    mov x14, x2
    mov w12, #0
12:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    ld1d {z2.d}, p0/z, [x11]
    ld1d {z3.d}, p0/z, [x14]
    fmopa za2.d, p0/m, p0/m, z0.d, z2.d
    fmopa za2.d, p0/m, p0/m, z1.d, z3.d
    fmopa za3.d, p0/m, p0/m, z1.d, z2.d
    fmops za3.d, p0/m, p0/m, z0.d, z3.d
    add x11, x11, #64
    add x14, x14, #64
    add w12, w12, #1
    cmp w12, #8
    b.ne 12b
    b 30f

20:
    ld2d {z0.d, z1.d}, p0/z, [x10]
    ld1d {z2.d}, p0/z, [x11]
    ld1d {z3.d}, p0/z, [x14]
    fmopa za0.d, p0/m, p0/m, z2.d, z0.d
    fmops za0.d, p0/m, p0/m, z3.d, z1.d
    fmopa za1.d, p0/m, p0/m, z2.d, z1.d
    fmopa za1.d, p0/m, p0/m, z3.d, z0.d
    add x10, x10, #128
    add x11, x11, #64
    add x14, x14, #64
    subs x16, x16, #1
    b.ne 20b

    mov x11, x1
    mov x14, x2
    mov w12, #0
21:
    mova z0.d, p0/m, za0v.d[w12, 0]
    mova z1.d, p0/m, za1v.d[w12, 0]
    ld1d {z2.d}, p0/z, [x11]
    ld1d {z3.d}, p0/z, [x14]
    fmopa za2.d, p0/m, p0/m, z0.d, z2.d
    fmops za2.d, p0/m, p0/m, z1.d, z3.d
    fmopa za3.d, p0/m, p0/m, z1.d, z2.d
    fmopa za3.d, p0/m, p0/m, z0.d, z3.d
    add x11, x11, #64
    add x14, x14, #64
    add w12, w12, #1
    cmp w12, #8
    b.ne 21b

30:
    mov x10, x0
    mov w12, #0
    tbnz x3, #1, 32f

31:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, #128
    add w12, w12, #1
    cmp w12, #8
    b.ne 31b
    b 40f

32:
    mova z0.d, p0/m, za2h.d[w12, 0]
    mova z1.d, p0/m, za3h.d[w12, 0]
    fmul z0.d, z0.d, z31.d
    fmul z1.d, z1.d, z31.d
    st2d {z0.d, z1.d}, p0, [x10]
    add x10, x10, #128
    add w12, w12, #1
    cmp w12, #8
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
