// Apple Silicon SME2 in-place square Complex<f32> transpose (SVL=512 bits, 16x16 tiles).
// Uses za0.s/za1.s for Tile A (Re/Im) and za2.s/za3.s for Tile B (Re/Im).
// x0: data (*mut Complex<f32>), x1: n (dimension). Returns w0 = 1 on success, w0 = 0 on fallback.
.arch_extension sme
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f
    cmp x1, #1
    b.ls 80f

    sub sp, sp, #80
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]

    lsl x2, x1, #3
    mov x19, #16

    smstart
    ptrue p0.s

    mov x6, #0
10:
    sub x7, x1, x6
    cmp x7, x19
    csel x7, x7, x19, lo
    whilelo p1.s, xzr, x7

    // Diagonal tile (r0, r0).
    madd x10, x6, x2, x0
    add x10, x10, x6, lsl #3
    mov x11, x10
    mov w12, #0
11:
    ld2w {z0.s, z1.s}, p1/z, [x10]
    mova za0h.s[w12, 0], p0/m, z0.s
    mova za1h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w7
    b.ne 11b

    mov w12, #0
12:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    st2w {z0.s, z1.s}, p1, [x11]
    add x11, x11, x2
    add w12, w12, #1
    cmp w12, w7
    b.ne 12b

    // Off-diagonal tile pairs (r0, c0) <-> (c0, r0).
    add x8, x6, #16
    cmp x8, x1
    b.hs 40f

20:
    sub x9, x1, x8
    cmp x9, x19
    csel x9, x9, x19, lo
    whilelo p2.s, xzr, x9

    madd x10, x6, x2, x0
    add x10, x10, x8, lsl #3
    mov x20, x10
    mov w12, #0
21:
    ld2w {z0.s, z1.s}, p2/z, [x10]
    mova za0h.s[w12, 0], p0/m, z0.s
    mova za1h.s[w12, 0], p0/m, z1.s
    add x10, x10, x2
    add w12, w12, #1
    cmp w12, w7
    b.ne 21b

    madd x11, x8, x2, x0
    add x11, x11, x6, lsl #3
    mov x16, x11
    mov w12, #0
22:
    ld2w {z0.s, z1.s}, p1/z, [x11]
    mova za2h.s[w12, 0], p0/m, z0.s
    mova za3h.s[w12, 0], p0/m, z1.s
    add x11, x11, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 22b

    mov w12, #0
23:
    mova z0.s, p0/m, za0v.s[w12, 0]
    mova z1.s, p0/m, za1v.s[w12, 0]
    st2w {z0.s, z1.s}, p1, [x16]
    add x16, x16, x2
    add w12, w12, #1
    cmp w12, w9
    b.ne 23b

    mov w12, #0
24:
    mova z0.s, p0/m, za2v.s[w12, 0]
    mova z1.s, p0/m, za3v.s[w12, 0]
    st2w {z0.s, z1.s}, p2, [x20]
    add x20, x20, x2
    add w12, w12, #1
    cmp w12, w7
    b.ne 24b

    add x8, x8, #16
    cmp x8, x1
    b.lo 20b

40:
    add x6, x6, #16
    cmp x6, x1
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
