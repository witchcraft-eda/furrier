// Apple Silicon SME2 single-smstart/smstop fused 16x16 in-ZA N=256 Complex<f32> Bailey 4-step FFT.
// Zero scratch memory, zero intermediate DRAM traffic: col-DFT16 -> twiddle in ZA -> row-DFT16 -> transposed store.
// x0: src (*const Complex<f32>), x1: dst (*mut Complex<f32>) [may alias src],
// x2: w16_cos (*const f32), x3: w16_sin (*const f32),
// x4: tw256_re (*const f32), x5: tw256_im (*const f32),
// x6: flags (bit 0 = inverse, bit 1 = apply_scale), w7: scale_bits (u32).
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
    dup z31.s, w7

    // Pass 1: 16-point column DFT across all 16 columns -> za0[k1, i2] (Re), za1[k1, i2] (Im).
    zero {za0.s, za1.s}
    mov x10, x0
    mov x11, x2
    mov x14, x3
    mov x16, #16
    tbnz x6, #0, 12f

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
    b 20f

12:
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
    b.ne 12b

20:
    // In-ZA twiddle multiply: za0/za1 * W_256^(+- k1*i2) -> za2/za3 (zero memory write!).
    // k1 = 0 has twiddle = 1+0i.
    mov w12, #0
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    mova za2h.s[w12, 0], p0/m, z0.s
    mova za3h.s[w12, 0], p0/m, z1.s

    add x10, x4, #64
    add x11, x5, #64
    mov w12, #1
21:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    ld1w {z2.s}, p0/z, [x10]
    ld1w {z3.s}, p0/z, [x11]
    tbz x6, #0, 22f
    fneg z3.s, p0/m, z3.s
22:
    fmul z4.s, z0.s, z2.s
    fmls z4.s, p0/m, z1.s, z3.s
    fmul z5.s, z1.s, z2.s
    fmla z5.s, p0/m, z0.s, z3.s
    mova za2h.s[w12, 0], p0/m, z4.s
    mova za3h.s[w12, 0], p0/m, z5.s
    add x10, x10, #64
    add x11, x11, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 21b

    // Pass 2: 16-point row DFT reading za2v/za3v (hardware transpose) -> za0[k2, k1], za1[k2, k1]!
    zero {za0.s, za1.s}
    mov x11, x2
    mov x14, x3
    mov w12, #0
    tbnz x6, #0, 32f

31:
    mova z0.s, p0/m, za2v.s[w12, 0]
    mova z1.s, p0/m, za3v.s[w12, 0]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    fmopa za0.s, p0/m, p0/m, z3.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    fmops za1.s, p0/m, p0/m, z3.s, z0.s
    add x11, x11, #64
    add x14, x14, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 31b
    b 40f

32:
    mova z0.s, p0/m, za2v.s[w12, 0]
    mova z1.s, p0/m, za3v.s[w12, 0]
    ld1w {z2.s}, p0/z, [x11]
    ld1w {z3.s}, p0/z, [x14]
    fmopa za0.s, p0/m, p0/m, z2.s, z0.s
    fmops za0.s, p0/m, p0/m, z3.s, z1.s
    fmopa za1.s, p0/m, p0/m, z2.s, z1.s
    fmopa za1.s, p0/m, p0/m, z3.s, z0.s
    add x11, x11, #64
    add x14, x14, #64
    add w12, w12, #1
    cmp w12, #16
    b.ne 32b

40:
    mov x10, x1
    mov w12, #0
    tbnz x6, #1, 42f

41:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 41b
    b 50f

42:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 42b

50:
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
