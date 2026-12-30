// Apple Silicon SME2 FMOPA batched N=16 Complex<f32> DFT (SVL=512 bits).
// Dual-tile 32-transform fast path (za0/za1 + za2/za3) with L1d transposed stack staging to
// eliminate MOVA-vs-FMOPA ZA hazards, plus 16-transform tail path for arbitrary batch counts.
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

    // ---- 32-transform dual-tile main loop (za0/za1 = batch A, za2/za3 = batch B) ----
5:
    sub x9, x3, x20
    cmp x9, #32
    b.lo 50f

    // Load 32 rows into za0..za3, transpose to stack[0..4096] (each n: 4 vectors = 256 B).
    mov x10, x1
    mov w12, #0
6:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    mova za0h.s[w12, 0], p0/m, z0.s
    mova za1h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 6b

    mov w12, #0
7:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    mova za2h.s[w12, 0], p0/m, z0.s
    mova za3h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 7b

    mov x14, x21
    mov w12, #0
8:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    mova z2.s, p0/m, za2v.s[w12, 0]
    mova z3.s, p0/m, za3v.s[w12, 0]
    st1w {z0.s}, p0, [x14]
    st1w {z1.s}, p0, [x14, #1, mul vl]
    st1w {z2.s}, p0, [x14, #2, mul vl]
    st1w {z3.s}, p0, [x14, #3, mul vl]
    add x14, x14, #256
    add w12, w12, #1
    cmp w12, #16
    b.ne 8b

    zero {za}
    mov x14, x21
    mov x10, x4
    mov x11, x5
    mov x22, #16
    cbnz x6, 15f

9:
    ld1w {z0.s}, p0/z, [x14]
    ld1w {z1.s}, p0/z, [x14, #1, mul vl]
    ld1w {z2.s}, p0/z, [x14, #2, mul vl]
    ld1w {z3.s}, p0/z, [x14, #3, mul vl]
    ld1w {z4.s}, p0/z, [x10]
    ld1w {z5.s}, p0/z, [x11]
    fmopa za0.s, p0/m, p0/m, z0.s, z4.s
    fmopa za0.s, p0/m, p0/m, z1.s, z5.s
    fmopa za1.s, p0/m, p0/m, z1.s, z4.s
    fmops za1.s, p0/m, p0/m, z0.s, z5.s
    fmopa za2.s, p0/m, p0/m, z2.s, z4.s
    fmopa za2.s, p0/m, p0/m, z3.s, z5.s
    fmopa za3.s, p0/m, p0/m, z3.s, z4.s
    fmops za3.s, p0/m, p0/m, z2.s, z5.s
    add x14, x14, #256
    add x10, x10, #64
    add x11, x11, #64
    subs x22, x22, #1
    b.ne 9b
    b 18f

15:
    ld1w {z0.s}, p0/z, [x14]
    ld1w {z1.s}, p0/z, [x14, #1, mul vl]
    ld1w {z2.s}, p0/z, [x14, #2, mul vl]
    ld1w {z3.s}, p0/z, [x14, #3, mul vl]
    ld1w {z4.s}, p0/z, [x10]
    ld1w {z5.s}, p0/z, [x11]
    fmopa za0.s, p0/m, p0/m, z0.s, z4.s
    fmops za0.s, p0/m, p0/m, z1.s, z5.s
    fmopa za1.s, p0/m, p0/m, z1.s, z4.s
    fmopa za1.s, p0/m, p0/m, z0.s, z5.s
    fmopa za2.s, p0/m, p0/m, z2.s, z4.s
    fmops za2.s, p0/m, p0/m, z3.s, z5.s
    fmopa za3.s, p0/m, p0/m, z3.s, z4.s
    fmopa za3.s, p0/m, p0/m, z2.s, z5.s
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
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 181b

    mov w12, #0
182:
    mova z0.s, p0/m, za2h.s[w12, 0]
    mova z1.s, p0/m, za3h.s[w12, 0]
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 182b
    b 25f

19:
    mov w12, #0
191:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 191b

    mov w12, #0
192:
    mova z0.s, p0/m, za2h.s[w12, 0]
    mova z1.s, p0/m, za3h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, #16
    b.ne 192b

25:
    add x1, x1, x2, lsl #5
    add x20, x20, #32
    b 5b

    // ---- Remainder loop (1..31 transforms in <= 16-row tiles) ----
50:
    cmp x20, x3
    b.hs 70f

    sub x9, x3, x20
    cmp x9, x19
    csel x9, x9, x19, lo

    mov x10, x1
    mov w12, #0
51:
    ld2w {z0.s, z1.s}, p0/z, [x10]
    mova za0h.s[w12, 0], p0/m, z0.s
    mova za1h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 51b

    mov x14, x21
    mov w12, #0
52:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    st1w {z0.s}, p0, [x14]
    st1w {z1.s}, p0, [x14, #1, mul vl]
    add x14, x14, #128
    add w12, w12, #1
    cmp w12, #16
    b.ne 52b

    zero {za0.s, za1.s}
    mov x14, x21
    mov x10, x4
    mov x11, x5
    mov x22, #16
    cbnz x6, 55f

53:
    ld1w {z0.s}, p0/z, [x14]
    ld1w {z1.s}, p0/z, [x14, #1, mul vl]
    ld1w {z2.s}, p0/z, [x10]
    ld1w {z3.s}, p0/z, [x11]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmopa za0.s, p0/m, p0/m, z1.s, z3.s
    fmopa za1.s, p0/m, p0/m, z1.s, z2.s
    fmops za1.s, p0/m, p0/m, z0.s, z3.s
    add x14, x14, #128
    add x10, x10, #64
    add x11, x11, #64
    subs x22, x22, #1
    b.ne 53b
    b 58f

55:
    ld1w {z0.s}, p0/z, [x14]
    ld1w {z1.s}, p0/z, [x14, #1, mul vl]
    ld1w {z2.s}, p0/z, [x10]
    ld1w {z3.s}, p0/z, [x11]
    fmopa za0.s, p0/m, p0/m, z0.s, z2.s
    fmops za0.s, p0/m, p0/m, z1.s, z3.s
    fmopa za1.s, p0/m, p0/m, z1.s, z2.s
    fmopa za1.s, p0/m, p0/m, z0.s, z3.s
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
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 581b
    b 60f

59:
    mova z0.s, p0/m, za0h.s[w12, 0]
    mova z1.s, p0/m, za1h.s[w12, 0]
    fmul z0.s, z0.s, z31.s
    fmul z1.s, z1.s, z31.s
    st2w {z0.s, z1.s}, p0, [x10]
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 59b

60:
    add x1, x1, x2, lsl #4
    add x20, x20, #16
    b 50b

70:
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
