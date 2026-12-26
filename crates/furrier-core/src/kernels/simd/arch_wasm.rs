//! WebAssembly `simd128` [`SimdVec`](super::SimdVec) implementations (`f64x2`, `f32x4`).

use core::arch::wasm32::{
    f32x4_add, f32x4_extract_lane, f32x4_gt, f32x4_max, f32x4_mul, f32x4_neg, f32x4_splat,
    f32x4_sqrt, f32x4_sub, f64x2_add, f64x2_extract_lane, f64x2_gt, f64x2_max, f64x2_mul,
    f64x2_neg, f64x2_splat, f64x2_sqrt, f64x2_sub, i32x4_add, i32x4_shl, i32x4_splat, i64x2_add,
    i64x2_shl, i64x2_splat, u32x4_shuffle, u64x2_shuffle, v128, v128_and, v128_load, v128_store,
};
use core::mem::MaybeUninit;

use broomstick_complex::Complex;

use super::SimdVec;

#[inline(always)]
fn transpose_4x4_f32(r0: v128, r1: v128, r2: v128, r3: v128) -> [v128; 4] {
    let t0 = u32x4_shuffle::<0, 4, 1, 5>(r0, r1);
    let t1 = u32x4_shuffle::<2, 6, 3, 7>(r0, r1);
    let t2 = u32x4_shuffle::<0, 4, 1, 5>(r2, r3);
    let t3 = u32x4_shuffle::<2, 6, 3, 7>(r2, r3);

    [
        u64x2_shuffle::<0, 2>(t0, t2),
        u64x2_shuffle::<1, 3>(t0, t2),
        u64x2_shuffle::<0, 2>(t1, t3),
        u64x2_shuffle::<1, 3>(t1, t3),
    ]
}

#[derive(Clone, Copy)]
pub(crate) struct WasmF64x2(v128);

impl SimdVec for WasmF64x2 {
    type Scalar = f64;
    const LANES: usize = 2;

    #[inline(always)]
    unsafe fn splat(v: f64) -> Self {
        Self(f64x2_splat(v))
    }

    #[inline(always)]
    unsafe fn add(self, rhs: Self) -> Self {
        Self(f64x2_add(self.0, rhs.0))
    }

    #[inline(always)]
    unsafe fn sub(self, rhs: Self) -> Self {
        Self(f64x2_sub(self.0, rhs.0))
    }

    #[inline(always)]
    unsafe fn mul(self, rhs: Self) -> Self {
        Self(f64x2_mul(self.0, rhs.0))
    }

    #[inline(always)]
    unsafe fn neg(self) -> Self {
        Self(f64x2_neg(self.0))
    }

    #[inline(always)]
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(f64x2_add(f64x2_mul(self.0, b.0), c.0))
    }

    #[inline(always)]
    unsafe fn fmsub(self, b: Self, c: Self) -> Self {
        Self(f64x2_sub(f64x2_mul(self.0, b.0), c.0))
    }

    #[inline(always)]
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(f64x2_sub(c.0, f64x2_mul(self.0, b.0)))
    }

    #[inline(always)]
    unsafe fn load_real(ptr: *const f64) -> Self {
        Self(unsafe { v128_load(ptr.cast::<v128>()) })
    }

    #[inline(always)]
    unsafe fn store_real(ptr: *mut MaybeUninit<f64>, v: Self) {
        unsafe { v128_store(ptr.cast::<v128>(), v.0) };
    }

    #[inline(always)]
    unsafe fn load_strided2(ptr: *const f64) -> [Self; 2] {
        unsafe {
            let a = v128_load(ptr.cast::<v128>());
            let b = v128_load(ptr.add(2).cast::<v128>());
            [
                Self(u64x2_shuffle::<0, 2>(a, b)),
                Self(u64x2_shuffle::<1, 3>(a, b)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided3(ptr: *const f64) -> [Self; 3] {
        unsafe {
            [
                Self::gather_real::<3>(ptr),
                Self::gather_real::<3>(ptr.add(1)),
                Self::gather_real::<3>(ptr.add(2)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided4(ptr: *const f64) -> [Self; 4] {
        unsafe {
            let a0 = v128_load(ptr.cast::<v128>());
            let a1 = v128_load(ptr.add(2).cast::<v128>());
            let b0 = v128_load(ptr.add(4).cast::<v128>());
            let b1 = v128_load(ptr.add(6).cast::<v128>());

            [
                Self(u64x2_shuffle::<0, 2>(a0, b0)),
                Self(u64x2_shuffle::<1, 3>(a0, b0)),
                Self(u64x2_shuffle::<0, 2>(a1, b1)),
                Self(u64x2_shuffle::<1, 3>(a1, b1)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided8(ptr: *const f64) -> [Self; 8] {
        unsafe {
            let a0 = v128_load(ptr.cast::<v128>());
            let a1 = v128_load(ptr.add(2).cast::<v128>());
            let a2 = v128_load(ptr.add(4).cast::<v128>());
            let a3 = v128_load(ptr.add(6).cast::<v128>());
            let b0 = v128_load(ptr.add(8).cast::<v128>());
            let b1 = v128_load(ptr.add(10).cast::<v128>());
            let b2 = v128_load(ptr.add(12).cast::<v128>());
            let b3 = v128_load(ptr.add(14).cast::<v128>());

            [
                Self(u64x2_shuffle::<0, 2>(a0, b0)),
                Self(u64x2_shuffle::<1, 3>(a0, b0)),
                Self(u64x2_shuffle::<0, 2>(a1, b1)),
                Self(u64x2_shuffle::<1, 3>(a1, b1)),
                Self(u64x2_shuffle::<0, 2>(a2, b2)),
                Self(u64x2_shuffle::<1, 3>(a2, b2)),
                Self(u64x2_shuffle::<0, 2>(a3, b3)),
                Self(u64x2_shuffle::<1, 3>(a3, b3)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided16(ptr: *const f64) -> [Self; 16] {
        unsafe {
            let a0 = v128_load(ptr.cast::<v128>());
            let a1 = v128_load(ptr.add(2).cast::<v128>());
            let a2 = v128_load(ptr.add(4).cast::<v128>());
            let a3 = v128_load(ptr.add(6).cast::<v128>());
            let a4 = v128_load(ptr.add(8).cast::<v128>());
            let a5 = v128_load(ptr.add(10).cast::<v128>());
            let a6 = v128_load(ptr.add(12).cast::<v128>());
            let a7 = v128_load(ptr.add(14).cast::<v128>());
            let b0 = v128_load(ptr.add(16).cast::<v128>());
            let b1 = v128_load(ptr.add(18).cast::<v128>());
            let b2 = v128_load(ptr.add(20).cast::<v128>());
            let b3 = v128_load(ptr.add(22).cast::<v128>());
            let b4 = v128_load(ptr.add(24).cast::<v128>());
            let b5 = v128_load(ptr.add(26).cast::<v128>());
            let b6 = v128_load(ptr.add(28).cast::<v128>());
            let b7 = v128_load(ptr.add(30).cast::<v128>());

            [
                Self(u64x2_shuffle::<0, 2>(a0, b0)),
                Self(u64x2_shuffle::<1, 3>(a0, b0)),
                Self(u64x2_shuffle::<0, 2>(a1, b1)),
                Self(u64x2_shuffle::<1, 3>(a1, b1)),
                Self(u64x2_shuffle::<0, 2>(a2, b2)),
                Self(u64x2_shuffle::<1, 3>(a2, b2)),
                Self(u64x2_shuffle::<0, 2>(a3, b3)),
                Self(u64x2_shuffle::<1, 3>(a3, b3)),
                Self(u64x2_shuffle::<0, 2>(a4, b4)),
                Self(u64x2_shuffle::<1, 3>(a4, b4)),
                Self(u64x2_shuffle::<0, 2>(a5, b5)),
                Self(u64x2_shuffle::<1, 3>(a5, b5)),
                Self(u64x2_shuffle::<0, 2>(a6, b6)),
                Self(u64x2_shuffle::<1, 3>(a6, b6)),
                Self(u64x2_shuffle::<0, 2>(a7, b7)),
                Self(u64x2_shuffle::<1, 3>(a7, b7)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn gather_real<const STRIDE: usize>(ptr: *const f64) -> Self {
        unsafe {
            let arr = [*ptr, *ptr.add(STRIDE)];
            Self(v128_load(arr.as_ptr().cast::<v128>()))
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved4(dst: *mut f64, v: [Self; 4]) {
        unsafe {
            v128_store(dst.cast::<v128>(), u64x2_shuffle::<0, 2>(v[0].0, v[1].0));
            v128_store(
                dst.add(2).cast::<v128>(),
                u64x2_shuffle::<0, 2>(v[2].0, v[3].0),
            );
            v128_store(
                dst.add(4).cast::<v128>(),
                u64x2_shuffle::<1, 3>(v[0].0, v[1].0),
            );
            v128_store(
                dst.add(6).cast::<v128>(),
                u64x2_shuffle::<1, 3>(v[2].0, v[3].0),
            );
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved8(dst: *mut f64, v: [Self; 8]) {
        unsafe {
            v128_store(dst.cast::<v128>(), u64x2_shuffle::<0, 2>(v[0].0, v[1].0));
            v128_store(
                dst.add(2).cast::<v128>(),
                u64x2_shuffle::<0, 2>(v[2].0, v[3].0),
            );
            v128_store(
                dst.add(4).cast::<v128>(),
                u64x2_shuffle::<0, 2>(v[4].0, v[5].0),
            );
            v128_store(
                dst.add(6).cast::<v128>(),
                u64x2_shuffle::<0, 2>(v[6].0, v[7].0),
            );

            v128_store(
                dst.add(8).cast::<v128>(),
                u64x2_shuffle::<1, 3>(v[0].0, v[1].0),
            );
            v128_store(
                dst.add(10).cast::<v128>(),
                u64x2_shuffle::<1, 3>(v[2].0, v[3].0),
            );
            v128_store(
                dst.add(12).cast::<v128>(),
                u64x2_shuffle::<1, 3>(v[4].0, v[5].0),
            );
            v128_store(
                dst.add(14).cast::<v128>(),
                u64x2_shuffle::<1, 3>(v[6].0, v[7].0),
            );
        }
    }

    #[inline(always)]
    unsafe fn load_transposed_real_block(base: *const f64, row_stride: usize, out: &mut [Self]) {
        unsafe {
            let r0 = v128_load(base.cast::<v128>());
            let r1 = v128_load(base.add(row_stride).cast::<v128>());
            out[0] = Self(u64x2_shuffle::<0, 2>(r0, r1));
            out[1] = Self(u64x2_shuffle::<1, 3>(r0, r1));
        }
    }

    #[inline(always)]
    unsafe fn load_complex(ptr: *const Complex<f64>) -> (Self, Self) {
        unsafe {
            let a = v128_load(ptr.cast::<v128>());
            let b = v128_load(ptr.add(1).cast::<v128>());
            (
                Self(u64x2_shuffle::<0, 2>(a, b)),
                Self(u64x2_shuffle::<1, 3>(a, b)),
            )
        }
    }

    #[inline(always)]
    unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
        unsafe {
            let a = u64x2_shuffle::<0, 2>(re.0, im.0);
            let b = u64x2_shuffle::<1, 3>(re.0, im.0);
            v128_store(ptr.cast::<v128>(), a);
            v128_store(ptr.add(1).cast::<v128>(), b);
        }
    }

    #[inline(always)]
    unsafe fn load_complex_rev(ptr: *const Complex<f64>) -> (Self, Self) {
        let (re, im) = unsafe { Self::load_complex(ptr) };
        (
            Self(u64x2_shuffle::<1, 0>(re.0, re.0)),
            Self(u64x2_shuffle::<1, 0>(im.0, im.0)),
        )
    }

    #[inline(always)]
    unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f64>>, re: Self, im: Self) {
        let r = Self(u64x2_shuffle::<1, 0>(re.0, re.0));
        let i = Self(u64x2_shuffle::<1, 0>(im.0, im.0));
        unsafe { Self::store_complex(ptr, r, i) };
    }

    #[inline(always)]
    unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f64>) -> (Self, Self) {
        unsafe {
            let a = v128_load(ptr.cast::<v128>());
            let b = v128_load(ptr.add(STRIDE).cast::<v128>());
            (
                Self(u64x2_shuffle::<0, 2>(a, b)),
                Self(u64x2_shuffle::<1, 3>(a, b)),
            )
        }
    }

    #[inline(always)]
    unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
        const INV_LN2: f64 = core::f64::consts::LOG2_E;
        const LN2_HI: f64 = 2_977_044_471.0 / 4_294_967_296.0;
        const LN2_LO: f64 = 1.908_214_929_270_587_8e-10;
        const SHIFT: f64 = 6_755_399_441_055_744.0;

        let zero = f64x2_splat(0.0);
        let one = f64x2_splat(1.0);
        let omz2 = f64x2_sub(one, f64x2_mul(z.0, z.0));
        let in_support = f64x2_gt(omz2, zero);
        let safe_omz2 = v128_and(in_support, omz2);

        let x_raw = f64x2_mul(beta.0, f64x2_sub(f64x2_sqrt(safe_omz2), one));
        let min_x = f64x2_splat(-708.0);
        let non_underflow = f64x2_gt(x_raw, min_x);
        let mask = v128_and(in_support, non_underflow);
        let x = f64x2_max(x_raw, min_x);

        let shift = f64x2_splat(SHIFT);
        let z_rnd = f64x2_add(f64x2_mul(x, f64x2_splat(INV_LN2)), shift);
        let kf = f64x2_sub(z_rnd, shift);
        let r = f64x2_sub(x, f64x2_mul(kf, f64x2_splat(LN2_HI)));
        let r = f64x2_sub(r, f64x2_mul(kf, f64x2_splat(LN2_LO)));

        let mut p = f64x2_splat(1.0 / 6_227_020_800.0);
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 479_001_600.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 39_916_800.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 3_628_800.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 362_880.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 40_320.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 5_040.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 720.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 120.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 24.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(1.0 / 6.0));
        p = f64x2_add(f64x2_mul(r, p), f64x2_splat(0.5));
        p = f64x2_add(f64x2_mul(r, p), one);
        p = f64x2_add(f64x2_mul(r, p), one);

        let pow2 = i64x2_shl(i64x2_add(z_rnd, i64x2_splat(1023)), 52);

        Self(v128_and(mask, f64x2_mul(p, pow2)))
    }

    #[inline(always)]
    unsafe fn hsum(self) -> f64 {
        f64x2_extract_lane::<0>(self.0) + f64x2_extract_lane::<1>(self.0)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct WasmF32x4(v128);

impl SimdVec for WasmF32x4 {
    type Scalar = f32;
    const LANES: usize = 4;

    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        Self(f32x4_splat(v))
    }

    #[inline(always)]
    unsafe fn add(self, rhs: Self) -> Self {
        Self(f32x4_add(self.0, rhs.0))
    }

    #[inline(always)]
    unsafe fn sub(self, rhs: Self) -> Self {
        Self(f32x4_sub(self.0, rhs.0))
    }

    #[inline(always)]
    unsafe fn mul(self, rhs: Self) -> Self {
        Self(f32x4_mul(self.0, rhs.0))
    }

    #[inline(always)]
    unsafe fn neg(self) -> Self {
        Self(f32x4_neg(self.0))
    }

    #[inline(always)]
    unsafe fn fmadd(self, b: Self, c: Self) -> Self {
        Self(f32x4_add(f32x4_mul(self.0, b.0), c.0))
    }

    #[inline(always)]
    unsafe fn fmsub(self, b: Self, c: Self) -> Self {
        Self(f32x4_sub(f32x4_mul(self.0, b.0), c.0))
    }

    #[inline(always)]
    unsafe fn fnmadd(self, b: Self, c: Self) -> Self {
        Self(f32x4_sub(c.0, f32x4_mul(self.0, b.0)))
    }

    #[inline(always)]
    unsafe fn load_real(ptr: *const f32) -> Self {
        Self(unsafe { v128_load(ptr.cast::<v128>()) })
    }

    #[inline(always)]
    unsafe fn store_real(ptr: *mut MaybeUninit<f32>, v: Self) {
        unsafe { v128_store(ptr.cast::<v128>(), v.0) };
    }

    #[inline(always)]
    unsafe fn load_strided2(ptr: *const f32) -> [Self; 2] {
        unsafe {
            let a = v128_load(ptr.cast::<v128>());
            let b = v128_load(ptr.add(4).cast::<v128>());
            [
                Self(u32x4_shuffle::<0, 2, 4, 6>(a, b)),
                Self(u32x4_shuffle::<1, 3, 5, 7>(a, b)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided3(ptr: *const f32) -> [Self; 3] {
        unsafe {
            [
                Self::gather_real::<3>(ptr),
                Self::gather_real::<3>(ptr.add(1)),
                Self::gather_real::<3>(ptr.add(2)),
            ]
        }
    }

    #[inline(always)]
    unsafe fn load_strided4(ptr: *const f32) -> [Self; 4] {
        let t = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.cast::<v128>()),
                v128_load(ptr.add(4).cast::<v128>()),
                v128_load(ptr.add(8).cast::<v128>()),
                v128_load(ptr.add(12).cast::<v128>()),
            )
        };

        [Self(t[0]), Self(t[1]), Self(t[2]), Self(t[3])]
    }

    #[inline(always)]
    unsafe fn load_strided8(ptr: *const f32) -> [Self; 8] {
        let lo = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.cast::<v128>()),
                v128_load(ptr.add(8).cast::<v128>()),
                v128_load(ptr.add(16).cast::<v128>()),
                v128_load(ptr.add(24).cast::<v128>()),
            )
        };
        let hi = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.add(4).cast::<v128>()),
                v128_load(ptr.add(12).cast::<v128>()),
                v128_load(ptr.add(20).cast::<v128>()),
                v128_load(ptr.add(28).cast::<v128>()),
            )
        };

        [
            Self(lo[0]),
            Self(lo[1]),
            Self(lo[2]),
            Self(lo[3]),
            Self(hi[0]),
            Self(hi[1]),
            Self(hi[2]),
            Self(hi[3]),
        ]
    }

    #[inline(always)]
    unsafe fn load_strided16(ptr: *const f32) -> [Self; 16] {
        let q0 = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.cast::<v128>()),
                v128_load(ptr.add(16).cast::<v128>()),
                v128_load(ptr.add(32).cast::<v128>()),
                v128_load(ptr.add(48).cast::<v128>()),
            )
        };
        let q1 = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.add(4).cast::<v128>()),
                v128_load(ptr.add(20).cast::<v128>()),
                v128_load(ptr.add(36).cast::<v128>()),
                v128_load(ptr.add(52).cast::<v128>()),
            )
        };
        let q2 = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.add(8).cast::<v128>()),
                v128_load(ptr.add(24).cast::<v128>()),
                v128_load(ptr.add(40).cast::<v128>()),
                v128_load(ptr.add(56).cast::<v128>()),
            )
        };
        let q3 = unsafe {
            transpose_4x4_f32(
                v128_load(ptr.add(12).cast::<v128>()),
                v128_load(ptr.add(28).cast::<v128>()),
                v128_load(ptr.add(44).cast::<v128>()),
                v128_load(ptr.add(60).cast::<v128>()),
            )
        };

        [
            Self(q0[0]),
            Self(q0[1]),
            Self(q0[2]),
            Self(q0[3]),
            Self(q1[0]),
            Self(q1[1]),
            Self(q1[2]),
            Self(q1[3]),
            Self(q2[0]),
            Self(q2[1]),
            Self(q2[2]),
            Self(q2[3]),
            Self(q3[0]),
            Self(q3[1]),
            Self(q3[2]),
            Self(q3[3]),
        ]
    }

    #[inline(always)]
    unsafe fn gather_real<const STRIDE: usize>(ptr: *const f32) -> Self {
        unsafe {
            let arr = [
                *ptr,
                *ptr.add(STRIDE),
                *ptr.add(2 * STRIDE),
                *ptr.add(3 * STRIDE),
            ];
            Self(v128_load(arr.as_ptr().cast::<v128>()))
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved4(dst: *mut f32, v: [Self; 4]) {
        let t = transpose_4x4_f32(v[0].0, v[1].0, v[2].0, v[3].0);
        unsafe {
            v128_store(dst.cast::<v128>(), t[0]);
            v128_store(dst.add(4).cast::<v128>(), t[1]);
            v128_store(dst.add(8).cast::<v128>(), t[2]);
            v128_store(dst.add(12).cast::<v128>(), t[3]);
        }
    }

    #[inline(always)]
    unsafe fn store_interleaved8(dst: *mut f32, v: [Self; 8]) {
        let lo = transpose_4x4_f32(v[0].0, v[1].0, v[2].0, v[3].0);
        let hi = transpose_4x4_f32(v[4].0, v[5].0, v[6].0, v[7].0);

        unsafe {
            for k in 0..4usize {
                v128_store(dst.add(8 * k).cast::<v128>(), lo[k]);
                v128_store(dst.add(8 * k + 4).cast::<v128>(), hi[k]);
            }
        }
    }

    #[inline(always)]
    unsafe fn load_transposed_real_block(base: *const f32, row_stride: usize, out: &mut [Self]) {
        let t = unsafe {
            transpose_4x4_f32(
                v128_load(base.cast::<v128>()),
                v128_load(base.add(row_stride).cast::<v128>()),
                v128_load(base.add(2 * row_stride).cast::<v128>()),
                v128_load(base.add(3 * row_stride).cast::<v128>()),
            )
        };
        out[0] = Self(t[0]);
        out[1] = Self(t[1]);
        out[2] = Self(t[2]);
        out[3] = Self(t[3]);
    }

    #[inline(always)]
    unsafe fn load_complex(ptr: *const Complex<f32>) -> (Self, Self) {
        unsafe {
            let a = v128_load(ptr.cast::<v128>());
            let b = v128_load(ptr.add(2).cast::<v128>());
            (
                Self(u32x4_shuffle::<0, 2, 4, 6>(a, b)),
                Self(u32x4_shuffle::<1, 3, 5, 7>(a, b)),
            )
        }
    }

    #[inline(always)]
    unsafe fn store_complex(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
        unsafe {
            let a = u32x4_shuffle::<0, 4, 1, 5>(re.0, im.0);
            let b = u32x4_shuffle::<2, 6, 3, 7>(re.0, im.0);
            v128_store(ptr.cast::<v128>(), a);
            v128_store(ptr.add(2).cast::<v128>(), b);
        }
    }

    #[inline(always)]
    unsafe fn load_complex_rev(ptr: *const Complex<f32>) -> (Self, Self) {
        let (re, im) = unsafe { Self::load_complex(ptr) };
        (
            Self(u32x4_shuffle::<3, 2, 1, 0>(re.0, re.0)),
            Self(u32x4_shuffle::<3, 2, 1, 0>(im.0, im.0)),
        )
    }

    #[inline(always)]
    unsafe fn store_complex_rev(ptr: *mut MaybeUninit<Complex<f32>>, re: Self, im: Self) {
        let r = Self(u32x4_shuffle::<3, 2, 1, 0>(re.0, re.0));
        let i = Self(u32x4_shuffle::<3, 2, 1, 0>(im.0, im.0));
        unsafe { Self::store_complex(ptr, r, i) };
    }

    #[inline(always)]
    unsafe fn gather_complex<const STRIDE: usize>(ptr: *const Complex<f32>) -> (Self, Self) {
        let mut re = [0.0_f32; 4];
        let mut im = [0.0_f32; 4];

        for k in 0..4 {
            let z = unsafe { *ptr.add(k * STRIDE) };
            re[k] = z.re;
            im[k] = z.im;
        }

        unsafe {
            (
                Self(v128_load(re.as_ptr().cast::<v128>())),
                Self(v128_load(im.as_ptr().cast::<v128>())),
            )
        }
    }

    #[inline(always)]
    unsafe fn es_kernel_vec(z: Self, beta: Self) -> Self {
        const INV_LN2: f32 = core::f32::consts::LOG2_E;
        const LN2_HI: f32 = 45_426.0 / 65_536.0;
        const LN2_LO: f32 = 1.428_606_8e-6;
        const SHIFT: f32 = 12_582_912.0;

        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let omz2 = f32x4_sub(one, f32x4_mul(z.0, z.0));
        let in_support = f32x4_gt(omz2, zero);
        let safe_omz2 = v128_and(in_support, omz2);

        let x_raw = f32x4_mul(beta.0, f32x4_sub(f32x4_sqrt(safe_omz2), one));
        let min_x = f32x4_splat(-87.0);
        let non_underflow = f32x4_gt(x_raw, min_x);
        let mask = v128_and(in_support, non_underflow);
        let x = f32x4_max(x_raw, min_x);

        let shift = f32x4_splat(SHIFT);
        let z_rnd = f32x4_add(f32x4_mul(x, f32x4_splat(INV_LN2)), shift);
        let kf = f32x4_sub(z_rnd, shift);
        let r = f32x4_sub(x, f32x4_mul(kf, f32x4_splat(LN2_HI)));
        let r = f32x4_sub(r, f32x4_mul(kf, f32x4_splat(LN2_LO)));

        let mut p = f32x4_splat(1.0 / 5_040.0);
        p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 720.0));
        p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 120.0));
        p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 24.0));
        p = f32x4_add(f32x4_mul(r, p), f32x4_splat(1.0 / 6.0));
        p = f32x4_add(f32x4_mul(r, p), f32x4_splat(0.5));
        p = f32x4_add(f32x4_mul(r, p), one);
        p = f32x4_add(f32x4_mul(r, p), one);

        let pow2 = i32x4_shl(i32x4_add(z_rnd, i32x4_splat(127)), 23);

        Self(v128_and(mask, f32x4_mul(p, pow2)))
    }

    #[inline(always)]
    unsafe fn hsum(self) -> f32 {
        (f32x4_extract_lane::<0>(self.0) + f32x4_extract_lane::<1>(self.0))
            + (f32x4_extract_lane::<2>(self.0) + f32x4_extract_lane::<3>(self.0))
    }
}
