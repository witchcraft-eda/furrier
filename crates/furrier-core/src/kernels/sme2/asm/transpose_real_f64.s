// Apple Silicon SME2 out-of-place strided real f64 transpose (SVL=512 bits, 8x8 ZA.d tiles).
// x0: src (*const f64), x1: src_stride (elems), x2: dst (*mut f64), x3: dst_stride (elems),
// x4: rows, x5: cols. Returns w0 = 1 on success, w0 = 0 on fallback.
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

    lsl x1, x1, #3
    lsl x3, x3, #3
    mov x19, #8
    mov x20, x0

    smstart
    ptrue p0.d

    mov x6, #0
10:
    sub x7, x4, x6
    cmp x7, x19
    csel x7, x7, x19, lo
    whilelo p2.d, xzr, x7

    mov x8, #0
20:
    sub x9, x5, x8
    cmp x9, #16
    b.lo 30f

    // Fast 8x16 dual-tile path (za0.d + za1.d = 128 B/row full cache line).
    add x10, x20, x8, lsl #3
    mov w12, #0
21:
    ld1d {za0h.d[w12, 0]}, p0/z, [x10]
    add x17, x10, #64
    ld1d {za1h.d[w12, 0]}, p0/z, [x17]
    add x10, x10, x1
    add w12, w12, #1
    cmp w12, w7
    b.ne 21b

    madd x11, x8, x3, x2
    add x11, x11, x6, lsl #3
    mov w12, #0
22:
    mova z0.d, p0/m, za0v.d[w12, 0]
    st1d {z0.d}, p2, [x11]
    add x11, x11, x3
    add w12, w12, #1
    cmp w12, #8
    b.ne 22b

    mov w12, #0
23:
    mova z0.d, p0/m, za1v.d[w12, 0]
    st1d {z0.d}, p2, [x11]
    add x11, x11, x3
    add w12, w12, #1
    cmp w12, #8
    b.ne 23b

    add x8, x8, #16
    cmp x8, x5
    b.lo 20b
    b 40f

30:
    cmp x9, x19
    csel x9, x9, x19, lo
    whilelo p1.d, xzr, x9

    add x10, x20, x8, lsl #3
    mov w12, #0
31:
    ld1d {za0h.d[w12, 0]}, p1/z, [x10]
    add x10, x10, x1
    add w12, w12, #1
    cmp w12, w7
    b.ne 31b

    madd x11, x8, x3, x2
    add x11, x11, x6, lsl #3
    mov w12, #0
32:
    mova z0.d, p0/m, za0v.d[w12, 0]
    st1d {z0.d}, p2, [x11]
    add x11, x11, x3
    add w12, w12, #1
    cmp w12, w9
    b.ne 32b

    add x8, x8, #8
    cmp x8, x5
    b.lo 20b

40:
    add x20, x20, x1, lsl #3
    add x6, x6, #8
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
