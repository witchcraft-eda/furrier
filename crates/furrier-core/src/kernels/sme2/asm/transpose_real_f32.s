// Apple Silicon SME2 out-of-place strided real f32 transpose (SVL=512 bits, 16x16 ZA.s tiles).
// x0: src (*const f32), x1: src_stride (elems), x2: dst (*mut f32), x3: dst_stride (elems),
// x4: rows, x5: cols. Returns w0 = 1 on success, w0 = 0 to fall back to NEON.
.arch_extension sme
    rdsvl x9, #1
    cmp x9, #64
    b.ne 90f
    mrs x9, SVCR
    cbnz x9, 90f
    mrs x9, TPIDR2_EL0
    cbnz x9, 90f
    cbz x4, 80f
    cbz x5, 80f

    sub sp, sp, #80
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]

    lsl x1, x1, #2
    lsl x3, x3, #2
    mov x19, #16
    mov x20, x0

    smstart
    ptrue p0.s

    mov x6, #0
10:
    sub x7, x4, x6
    cmp x7, x19
    csel x7, x7, x19, lo
    whilelo p2.s, xzr, x7

    mov x8, #0
20:
    sub x9, x5, x8
    cmp x9, #32
    b.lo 30f

    // Fast 16x32 dual-tile path (za0.s + za1.s = 128 B/row full Apple Silicon cache line).
    add x10, x20, x8, lsl #2
    mov w12, #0
21:
    ld1w {za0h.s[w12, 0]}, p0/z, [x10]
    add x17, x10, #64
    ld1w {za1h.s[w12, 0]}, p0/z, [x17]
    add x10, x10, x1
    add w12, w12, #1
    cmp w12, w7
    b.ne 21b

    madd x11, x8, x3, x2
    add x11, x11, x6, lsl #2
    mov w12, #0
22:
    mova z0.s, p0/m, za0v.s[w12, 0]
    st1w {z0.s}, p2, [x11]
    add x11, x11, x3
    add w12, w12, #1
    cmp w12, #16
    b.ne 22b

    mov w12, #0
23:
    mova z0.s, p0/m, za1v.s[w12, 0]
    st1w {z0.s}, p2, [x11]
    add x11, x11, x3
    add w12, w12, #1
    cmp w12, #16
    b.ne 23b

    add x8, x8, #32
    cmp x8, x5
    b.lo 20b
    b 40f

30:
    // Single-tile path (handles remaining 1..31 columns in <= 16-col tiles with whilelo).
    cmp x9, x19
    csel x9, x9, x19, lo
    whilelo p1.s, xzr, x9

    add x10, x20, x8, lsl #2
    mov w12, #0
31:
    ld1w {za0h.s[w12, 0]}, p1/z, [x10]
    add x10, x10, x1
    add w12, w12, #1
    cmp w12, w7
    b.ne 31b

    madd x11, x8, x3, x2
    add x11, x11, x6, lsl #2
    mov w12, #0
32:
    mova z0.s, p0/m, za0v.s[w12, 0]
    st1w {z0.s}, p2, [x11]
    add x11, x11, x3
    add w12, w12, #1
    cmp w12, w9
    b.ne 32b

    add x8, x8, #16
    cmp x8, x5
    b.lo 20b

40:
    add x20, x20, x1, lsl #4
    add x6, x6, #16
    cmp x6, x4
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
