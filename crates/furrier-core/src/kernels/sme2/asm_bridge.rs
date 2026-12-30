//! Naked AArch64 SME2 streaming-mode assembly microkernels (SVL=512 bits).
//!
//! Every kernel verifies `rdsvl == 64`, inactive `SVCR`, and inactive `TPIDR2_EL0` before
//! touching SME state or memory, saves/restores callee-saved `d8..d15` and GPRs around
//! `smstart`/`smstop`, leaves `x18` untouched, and returns `1` on success or `0` to trigger
//! seamless NEON fallback.

#![deny(unsafe_op_in_unsafe_fn)]

use broomstick_complex::Complex;

/// ABI descriptor shared with `fmopa_dft{8,16,32}_batch_{f32,f64}.s`.
#[repr(C)]
pub(super) struct Sme2BatchDesc<S> {
    pub(super) data: *mut Complex<S>,
    pub(super) row_stride: usize,
    pub(super) batch: usize,
    pub(super) w_cos: *const S,
    pub(super) w_sin: *const S,
    pub(super) inverse: usize,
    pub(super) apply_scale: usize,
    pub(super) scale: S,
}

const _: () = {
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, data) == 0);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, row_stride) == 8);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, batch) == 16);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, w_cos) == 24);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, w_sin) == 32);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, inverse) == 40);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, apply_scale) == 48);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f32>, scale) == 56);

    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, data) == 0);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, row_stride) == 8);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, batch) == 16);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, w_cos) == 24);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, w_sin) == 32);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, inverse) == 40);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, apply_scale) == 48);
    assert!(core::mem::offset_of!(Sme2BatchDesc<f64>, scale) == 56);
};

/// ABI descriptor shared with `fmopa_cols{8,16,32}_{f32,f64}.s`.
#[repr(C)]
pub(super) struct Sme2ColsDesc<S> {
    pub(super) data: *mut Complex<S>,
    pub(super) row_stride: usize,
    pub(super) cols: usize,
    pub(super) w_cos: *const S,
    pub(super) w_sin: *const S,
    pub(super) tw_re: *const S,
    pub(super) tw_im: *const S,
    pub(super) tw_stride: usize,
    pub(super) inverse: usize,
    pub(super) apply_scale: usize,
    pub(super) scale: S,
}

const _: () = {
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, data) == 0);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, row_stride) == 8);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, cols) == 16);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, w_cos) == 24);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, w_sin) == 32);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, tw_re) == 40);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, tw_im) == 48);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, tw_stride) == 56);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, inverse) == 64);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, apply_scale) == 72);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f32>, scale) == 80);

    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, data) == 0);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, row_stride) == 8);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, cols) == 16);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, w_cos) == 24);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, w_sin) == 32);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, tw_re) == 40);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, tw_im) == 48);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, tw_stride) == 56);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, inverse) == 64);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, apply_scale) == 72);
    assert!(core::mem::offset_of!(Sme2ColsDesc<f64>, scale) == 80);
};

// SAFETY: Base AArch64 C ABI, restores d8-d15, x19-x20 and SP, leaves x18 untouched.
// Checks SVL=512 and inactive SVCR/TPIDR2 before smstart. Caller guarantees valid disjoint
// `src[rows x cols]` with `src_stride` and writable `dst[cols x rows]` with `dst_stride`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_real_f32_asm(
    src: *const f32,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("asm/transpose_real_f32.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `data` spans at least `n * n` valid mutable `f32` elements.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_square_real_f32_asm(data: *mut f32, n: usize) -> u32 {
    core::arch::naked_asm!(
        include_str!("asm/transpose_square_real_f32.s"),
        options(raw)
    );
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees disjoint valid `src[rows x cols]` and writable `dst[cols x rows]`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_complex_f32_asm(
    src: *const Complex<f32>,
    src_stride: usize,
    dst: *mut Complex<f32>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("asm/transpose_complex_f32.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `data` spans at least `n * n` valid mutable `Complex<f32>` elements.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_square_complex_f32_asm(
    data: *mut Complex<f32>,
    n: usize,
) -> u32 {
    core::arch::naked_asm!(
        include_str!("asm/transpose_square_complex_f32.s"),
        options(raw)
    );
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees disjoint valid `src[rows x cols]` and writable `dst[cols x rows]`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_real_f64_asm(
    src: *const f64,
    src_stride: usize,
    dst: *mut f64,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("asm/transpose_real_f64.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `data` spans at least `n * n` valid mutable `f64` elements.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_square_real_f64_asm(data: *mut f64, n: usize) -> u32 {
    core::arch::naked_asm!(
        include_str!("asm/transpose_square_real_f64.s"),
        options(raw)
    );
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees disjoint valid `src[rows x cols]` and writable `dst[cols x rows]`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_complex_f64_asm(
    src: *const Complex<f64>,
    src_stride: usize,
    dst: *mut Complex<f64>,
    dst_stride: usize,
    rows: usize,
    cols: usize,
) -> u32 {
    core::arch::naked_asm!(include_str!("asm/transpose_complex_f64.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `data` spans at least `n * n` valid mutable `Complex<f64>` elements.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn transpose_square_complex_f64_asm(
    data: *mut Complex<f64>,
    n: usize,
) -> u32 {
    core::arch::naked_asm!(
        include_str!("asm/transpose_square_complex_f64.s"),
        options(raw)
    );
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees valid `desc` referencing `batch` rows of length 16 with stride `row_stride`
// and initialized 16x16 DFT cos/sin tables.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_dft16_batch_f32_asm(desc: *const Sme2BatchDesc<f32>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_dft16_batch_f32.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees valid `desc` referencing `batch` rows of length 32 with stride `row_stride`
// and initialized 32x32 DFT cos/sin tables.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_dft32_batch_f32_asm(desc: *const Sme2BatchDesc<f32>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_dft32_batch_f32.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; requires FEAT_SME_F64F64, SVL=512, and inactive SME state.
// Caller guarantees valid `desc` referencing `batch` rows of length 8 and 8x8 DFT tables.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_dft8_batch_f64_asm(desc: *const Sme2BatchDesc<f64>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_dft8_batch_f64.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; requires FEAT_SME_F64F64, SVL=512, and inactive SME state.
// Caller guarantees valid `desc` referencing `batch` rows of length 16 and 16x16 DFT tables.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_dft16_batch_f64_asm(desc: *const Sme2BatchDesc<f64>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_dft16_batch_f64.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `desc.data` spans 16 rows of `desc.cols` with `desc.row_stride`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_cols16_f32_asm(desc: *const Sme2ColsDesc<f32>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_cols16_f32.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `desc.data` spans 32 rows of `desc.cols` with `desc.row_stride`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_cols32_f32_asm(desc: *const Sme2ColsDesc<f32>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_cols32_f32.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; requires FEAT_SME_F64F64, SVL=512, and inactive SME state.
// Caller guarantees `desc.data` spans 8 rows of `desc.cols` with `desc.row_stride`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_cols8_f64_asm(desc: *const Sme2ColsDesc<f64>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_cols8_f64.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; requires FEAT_SME_F64F64, SVL=512, and inactive SME state.
// Caller guarantees `desc.data` spans 16 rows of `desc.cols` with `desc.row_stride`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_cols16_f64_asm(desc: *const Sme2ColsDesc<f64>) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_cols16_f64.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `src` and `dst` each span at least 256 `Complex<f32>` (aliasing allowed)
// and `w16_{cos,sin}` / `tw256_{re,im}` span 256 `f32` elements each.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_fft256_f32_fused_asm(
    src: *const Complex<f32>,
    dst: *mut Complex<f32>,
    w16_cos: *const f32,
    w16_sin: *const f32,
    tw256_re: *const f32,
    tw256_im: *const f32,
    flags: usize,
    scale_bits: u32,
) -> u32 {
    core::arch::naked_asm!(include_str!("asm/fmopa_fft256_f32_fused.s"), options(raw));
}

// SAFETY: Base AArch64 C ABI; checks SVL=512 and inactive SME state before smstart.
// Caller guarantees `data` spans at least 256 `Complex<f32>` and `w16_{cos,sin}` span 256 `f32`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_fft2d_16x16_f32_fused_asm(
    data: *mut Complex<f32>,
    w16_cos: *const f32,
    w16_sin: *const f32,
    flags: usize,
    scale_bits: u32,
) -> u32 {
    core::arch::naked_asm!(
        include_str!("asm/fmopa_fft2d_16x16_f32_fused.s"),
        options(raw)
    );
}

// SAFETY: Base AArch64 C ABI; requires FEAT_SME_F64F64, SVL=512, and inactive SME state.
// Caller guarantees `data` spans at least 64 `Complex<f64>` and `w8_{cos,sin}` span 64 `f64`.
#[unsafe(naked)]
pub(super) unsafe extern "C" fn fmopa_fft2d_8x8_f64_fused_asm(
    data: *mut Complex<f64>,
    w8_cos: *const f64,
    w8_sin: *const f64,
    flags: usize,
    scale_bits: u64,
) -> u32 {
    core::arch::naked_asm!(
        include_str!("asm/fmopa_fft2d_8x8_f64_fused.s"),
        options(raw)
    );
}
