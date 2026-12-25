//! Reference FFT backend wrappers: FFTW3 (`ESTIMATE` / `MEASURE`), Apple Accelerate (`vDSP`),
//! and `pocketfft`.

#![allow(dead_code)]

use furrier::{Complex32, Complex64};

// ============================================================================
// 1. FFTW3 (libfftw3 / libfftw3f)
// ============================================================================

#[cfg(has_fftw3)]
pub mod fftw3 {
    use super::*;
    use std::ffi::{c_int, c_uint, c_void};

    pub const FFTW_FORWARD: c_int = -1;
    pub const FFTW_BACKWARD: c_int = 1;
    pub const FFTW_MEASURE: c_uint = 0;
    pub const FFTW_ESTIMATE: c_uint = 1 << 6;

    #[repr(C)]
    struct FftwPlanOpaque(c_void);
    type FftwPlan = *mut FftwPlanOpaque;
    type FftwfPlan = *mut FftwPlanOpaque;

    unsafe extern "C" {
        fn fftw_plan_dft_1d(
            n: c_int,
            in_ptr: *mut Complex64,
            out_ptr: *mut Complex64,
            sign: c_int,
            flags: c_uint,
        ) -> FftwPlan;
        fn fftw_plan_dft_r2c_1d(
            n: c_int,
            in_ptr: *mut f64,
            out_ptr: *mut Complex64,
            flags: c_uint,
        ) -> FftwPlan;
        fn fftw_plan_dft_2d(
            n0: c_int,
            n1: c_int,
            in_ptr: *mut Complex64,
            out_ptr: *mut Complex64,
            sign: c_int,
            flags: c_uint,
        ) -> FftwPlan;
        fn fftw_plan_many_dft(
            rank: c_int,
            n: *const c_int,
            howmany: c_int,
            in_ptr: *mut Complex64,
            inembed: *const c_int,
            istride: c_int,
            idist: c_int,
            out_ptr: *mut Complex64,
            onembed: *const c_int,
            ostride: c_int,
            odist: c_int,
            sign: c_int,
            flags: c_uint,
        ) -> FftwPlan;
        fn fftw_execute_dft(plan: FftwPlan, in_ptr: *mut Complex64, out_ptr: *mut Complex64);
        fn fftw_execute_dft_r2c(plan: FftwPlan, in_ptr: *mut f64, out_ptr: *mut Complex64);
        fn fftw_destroy_plan(plan: FftwPlan);

        fn fftwf_plan_dft_1d(
            n: c_int,
            in_ptr: *mut Complex32,
            out_ptr: *mut Complex32,
            sign: c_int,
            flags: c_uint,
        ) -> FftwfPlan;
        fn fftwf_plan_many_dft(
            rank: c_int,
            n: *const c_int,
            howmany: c_int,
            in_ptr: *mut Complex32,
            inembed: *const c_int,
            istride: c_int,
            idist: c_int,
            out_ptr: *mut Complex32,
            onembed: *const c_int,
            ostride: c_int,
            odist: c_int,
            sign: c_int,
            flags: c_uint,
        ) -> FftwfPlan;
        fn fftwf_execute_dft(plan: FftwfPlan, in_ptr: *mut Complex32, out_ptr: *mut Complex32);
        fn fftwf_destroy_plan(plan: FftwfPlan);
    }

    pub struct Plan1DF64 {
        plan: FftwPlan,
    }

    impl Plan1DF64 {
        pub fn new_in_place(n: usize, flags: c_uint) -> Self {
            let mut tmp = vec![Complex64::ZERO; n];
            let plan = unsafe {
                fftw_plan_dft_1d(
                    n as c_int,
                    tmp.as_mut_ptr(),
                    tmp.as_mut_ptr(),
                    FFTW_FORWARD,
                    flags,
                )
            };
            assert!(!plan.is_null(), "fftw_plan_dft_1d returned null for N={n}");
            Self { plan }
        }

        #[inline]
        pub fn execute_in_place(&self, buf: &mut [Complex64]) {
            unsafe {
                fftw_execute_dft(self.plan, buf.as_mut_ptr(), buf.as_mut_ptr());
            }
        }
    }

    impl Drop for Plan1DF64 {
        fn drop(&mut self) {
            unsafe { fftw_destroy_plan(self.plan) };
        }
    }

    pub struct Plan1DF32 {
        plan: FftwfPlan,
    }

    impl Plan1DF32 {
        pub fn new_in_place(n: usize, flags: c_uint) -> Self {
            let mut tmp = vec![Complex32::ZERO; n];
            let plan = unsafe {
                fftwf_plan_dft_1d(
                    n as c_int,
                    tmp.as_mut_ptr(),
                    tmp.as_mut_ptr(),
                    FFTW_FORWARD,
                    flags,
                )
            };
            assert!(!plan.is_null(), "fftwf_plan_dft_1d returned null for N={n}");
            Self { plan }
        }

        #[inline]
        pub fn execute_in_place(&self, buf: &mut [Complex32]) {
            unsafe {
                fftwf_execute_dft(self.plan, buf.as_mut_ptr(), buf.as_mut_ptr());
            }
        }
    }

    impl Drop for Plan1DF32 {
        fn drop(&mut self) {
            unsafe { fftwf_destroy_plan(self.plan) };
        }
    }

    pub struct PlanR2CF64 {
        plan: FftwPlan,
    }

    impl PlanR2CF64 {
        pub fn new(n: usize, flags: c_uint) -> Self {
            let mut tmp_in = vec![0.0_f64; n];
            let mut tmp_out = vec![Complex64::ZERO; n / 2 + 1];
            let plan = unsafe {
                fftw_plan_dft_r2c_1d(n as c_int, tmp_in.as_mut_ptr(), tmp_out.as_mut_ptr(), flags)
            };
            assert!(
                !plan.is_null(),
                "fftw_plan_dft_r2c_1d returned null for N={n}"
            );
            Self { plan }
        }

        #[inline]
        pub fn execute(&self, input: &mut [f64], output: &mut [Complex64]) {
            unsafe {
                fftw_execute_dft_r2c(self.plan, input.as_mut_ptr(), output.as_mut_ptr());
            }
        }
    }

    impl Drop for PlanR2CF64 {
        fn drop(&mut self) {
            unsafe { fftw_destroy_plan(self.plan) };
        }
    }

    pub struct Plan2DF64 {
        plan: FftwPlan,
    }

    impl Plan2DF64 {
        pub fn new_in_place(rows: usize, cols: usize, flags: c_uint) -> Self {
            let mut tmp = vec![Complex64::ZERO; rows * cols];
            let plan = unsafe {
                fftw_plan_dft_2d(
                    rows as c_int,
                    cols as c_int,
                    tmp.as_mut_ptr(),
                    tmp.as_mut_ptr(),
                    FFTW_FORWARD,
                    flags,
                )
            };
            assert!(
                !plan.is_null(),
                "fftw_plan_dft_2d returned null for {rows}x{cols}"
            );
            Self { plan }
        }

        #[inline]
        pub fn execute_in_place(&self, buf: &mut [Complex64]) {
            unsafe {
                fftw_execute_dft(self.plan, buf.as_mut_ptr(), buf.as_mut_ptr());
            }
        }
    }

    impl Drop for Plan2DF64 {
        fn drop(&mut self) {
            unsafe { fftw_destroy_plan(self.plan) };
        }
    }

    pub struct PlanBatchF64 {
        plan: FftwPlan,
    }

    impl PlanBatchF64 {
        pub fn new_in_place(batch: usize, n: usize, flags: c_uint) -> Self {
            let mut tmp = vec![Complex64::ZERO; batch * n];
            let dims = [n as c_int];
            let plan = unsafe {
                fftw_plan_many_dft(
                    1,
                    dims.as_ptr(),
                    batch as c_int,
                    tmp.as_mut_ptr(),
                    std::ptr::null(),
                    1,
                    n as c_int,
                    tmp.as_mut_ptr(),
                    std::ptr::null(),
                    1,
                    n as c_int,
                    FFTW_FORWARD,
                    flags,
                )
            };
            assert!(
                !plan.is_null(),
                "fftw_plan_many_dft returned null for {batch}x{n}"
            );
            Self { plan }
        }

        #[inline]
        pub fn execute_in_place(&self, buf: &mut [Complex64]) {
            unsafe {
                fftw_execute_dft(self.plan, buf.as_mut_ptr(), buf.as_mut_ptr());
            }
        }
    }

    impl Drop for PlanBatchF64 {
        fn drop(&mut self) {
            unsafe { fftw_destroy_plan(self.plan) };
        }
    }

    pub struct PlanBatchF32 {
        plan: FftwfPlan,
    }

    impl PlanBatchF32 {
        pub fn new_in_place(batch: usize, n: usize, flags: c_uint) -> Self {
            let mut tmp = vec![Complex32::ZERO; batch * n];
            let dims = [n as c_int];
            let plan = unsafe {
                fftwf_plan_many_dft(
                    1,
                    dims.as_ptr(),
                    batch as c_int,
                    tmp.as_mut_ptr(),
                    std::ptr::null(),
                    1,
                    n as c_int,
                    tmp.as_mut_ptr(),
                    std::ptr::null(),
                    1,
                    n as c_int,
                    FFTW_FORWARD,
                    flags,
                )
            };
            assert!(
                !plan.is_null(),
                "fftwf_plan_many_dft returned null for {batch}x{n}"
            );
            Self { plan }
        }

        #[inline]
        pub fn execute_in_place(&self, buf: &mut [Complex32]) {
            unsafe {
                fftwf_execute_dft(self.plan, buf.as_mut_ptr(), buf.as_mut_ptr());
            }
        }
    }

    impl Drop for PlanBatchF32 {
        fn drop(&mut self) {
            unsafe { fftwf_destroy_plan(self.plan) };
        }
    }
}

// ============================================================================
// 2. Apple Accelerate (vDSP)
// ============================================================================

#[cfg(has_vdsp)]
pub mod vdsp {
    use super::*;
    use std::ffi::{c_int, c_void};

    const VDSP_DFT_FORWARD: c_int = 1;
    const K_FFT_DIRECTION_FORWARD: c_int = 1;
    const K_FFT_RADIX2: c_int = 0;

    #[repr(C)]
    struct DspDoubleSplitComplex {
        realp: *mut f64,
        imagp: *mut f64,
    }

    unsafe extern "C" {
        fn vDSP_DFT_zop_CreateSetupD(
            previous: *mut c_void,
            length: usize,
            direction: c_int,
        ) -> *mut c_void;
        fn vDSP_DFT_zop_CreateSetup(
            previous: *mut c_void,
            length: usize,
            direction: c_int,
        ) -> *mut c_void;
        fn vDSP_DFT_zrop_CreateSetupD(
            previous: *mut c_void,
            length: usize,
            direction: c_int,
        ) -> *mut c_void;
        fn vDSP_DFT_ExecuteD(
            setup: *const c_void,
            ir: *const f64,
            ii: *const f64,
            or: *mut f64,
            oi: *mut f64,
        );
        fn vDSP_DFT_Execute(
            setup: *const c_void,
            ir: *const f32,
            ii: *const f32,
            or: *mut f32,
            oi: *mut f32,
        );
        fn vDSP_DFT_DestroySetupD(setup: *mut c_void);
        fn vDSP_DFT_DestroySetup(setup: *mut c_void);

        fn vDSP_create_fftsetupD(log2n: usize, radix: c_int) -> *mut c_void;
        fn vDSP_destroy_fftsetupD(setup: *mut c_void);
        fn vDSP_fft2d_zopD(
            setup: *mut c_void,
            a: *const DspDoubleSplitComplex,
            ia0: isize,
            ia1: isize,
            c: *const DspDoubleSplitComplex,
            ic0: isize,
            ic1: isize,
            log2n0: usize,
            log2n1: usize,
            direction: c_int,
        );
    }

    pub struct Dft1DF64 {
        setup: *mut c_void,
    }

    impl Dft1DF64 {
        pub fn new(n: usize) -> Option<Self> {
            let setup = unsafe { vDSP_DFT_zop_CreateSetupD(std::ptr::null_mut(), n, VDSP_DFT_FORWARD) };
            if setup.is_null() {
                None
            } else {
                Some(Self { setup })
            }
        }

        #[inline]
        pub fn execute_split(&self, ir: &[f64], ii: &[f64], or: &mut [f64], oi: &mut [f64]) {
            unsafe {
                vDSP_DFT_ExecuteD(
                    self.setup,
                    ir.as_ptr(),
                    ii.as_ptr(),
                    or.as_mut_ptr(),
                    oi.as_mut_ptr(),
                );
            }
        }
    }

    impl Drop for Dft1DF64 {
        fn drop(&mut self) {
            unsafe { vDSP_DFT_DestroySetupD(self.setup) };
        }
    }

    pub struct Dft1DF32 {
        setup: *mut c_void,
    }

    impl Dft1DF32 {
        pub fn new(n: usize) -> Option<Self> {
            let setup = unsafe { vDSP_DFT_zop_CreateSetup(std::ptr::null_mut(), n, VDSP_DFT_FORWARD) };
            if setup.is_null() {
                None
            } else {
                Some(Self { setup })
            }
        }

        #[inline]
        pub fn execute_split(&self, ir: &[f32], ii: &[f32], or: &mut [f32], oi: &mut [f32]) {
            unsafe {
                vDSP_DFT_Execute(
                    self.setup,
                    ir.as_ptr(),
                    ii.as_ptr(),
                    or.as_mut_ptr(),
                    oi.as_mut_ptr(),
                );
            }
        }
    }

    impl Drop for Dft1DF32 {
        fn drop(&mut self) {
            unsafe { vDSP_DFT_DestroySetup(self.setup) };
        }
    }

    /// Real-to-complex forward DFT via `vDSP_DFT_zrop_CreateSetupD`.
    /// Note: Apple's `vDSP_DFT_zrop` scales forward results by `2.0` and packs Nyquist into `oi[0]`.
    pub struct Rfft1DF64 {
        n: usize,
        setup: *mut c_void,
    }

    impl Rfft1DF64 {
        pub fn new(n: usize) -> Option<Self> {
            if n < 8 || !n.is_multiple_of(2) {
                return None;
            }
            let setup = unsafe {
                vDSP_DFT_zrop_CreateSetupD(std::ptr::null_mut(), n, VDSP_DFT_FORWARD)
            };
            if setup.is_null() {
                None
            } else {
                Some(Self { n, setup })
            }
        }

        #[inline]
        pub fn execute_packed(&self, ir: &[f64], ii: &[f64], or: &mut [f64], oi: &mut [f64]) {
            unsafe {
                vDSP_DFT_ExecuteD(
                    self.setup,
                    ir.as_ptr(),
                    ii.as_ptr(),
                    or.as_mut_ptr(),
                    oi.as_mut_ptr(),
                );
            }
        }

        pub fn unpack_to_complex(&self, or: &[f64], oi: &[f64]) -> Vec<Complex64> {
            let half = self.n / 2;
            let mut out = Vec::with_capacity(half + 1);
            out.push(Complex64::new(0.5 * or[0], 0.0));
            for k in 1..half {
                out.push(Complex64::new(0.5 * or[k], 0.5 * oi[k]));
            }
            out.push(Complex64::new(0.5 * oi[0], 0.0));
            out
        }
    }

    impl Drop for Rfft1DF64 {
        fn drop(&mut self) {
            unsafe { vDSP_DFT_DestroySetupD(self.setup) };
        }
    }

    pub struct Fft2DF64 {
        setup: *mut c_void,
        log2_cols: usize,
        log2_rows: usize,
    }

    impl Fft2DF64 {
        pub fn new(rows: usize, cols: usize) -> Option<Self> {
            if !rows.is_power_of_two() || !cols.is_power_of_two() || rows < 2 || cols < 2 {
                return None;
            }
            let log2_rows = rows.trailing_zeros() as usize;
            let log2_cols = cols.trailing_zeros() as usize;
            let max_log2 = log2_rows.max(log2_cols);
            let setup = unsafe { vDSP_create_fftsetupD(max_log2, K_FFT_RADIX2) };
            if setup.is_null() {
                None
            } else {
                Some(Self {
                    setup,
                    log2_cols,
                    log2_rows,
                })
            }
        }

        #[inline]
        pub fn execute_split(&self, ir: &mut [f64], ii: &mut [f64], or: &mut [f64], oi: &mut [f64]) {
            let a = DspDoubleSplitComplex {
                realp: ir.as_mut_ptr(),
                imagp: ii.as_mut_ptr(),
            };
            let c = DspDoubleSplitComplex {
                realp: or.as_mut_ptr(),
                imagp: oi.as_mut_ptr(),
            };
            unsafe {
                vDSP_fft2d_zopD(
                    self.setup,
                    &a,
                    1,
                    0,
                    &c,
                    1,
                    0,
                    self.log2_cols,
                    self.log2_rows,
                    K_FFT_DIRECTION_FORWARD,
                );
            }
        }
    }

    impl Drop for Fft2DF64 {
        fn drop(&mut self) {
            unsafe { vDSP_destroy_fftsetupD(self.setup) };
        }
    }
}

// ============================================================================
// 3. pocketfft (NumPy / SciPy C++ Reference FFT)
// ============================================================================

#[cfg(has_pocketfft)]
pub mod pocketfft {
    use super::*;
    use std::ffi::c_int;

    unsafe extern "C" {
        fn pfft_c2c_1d_f64(
            n: usize,
            in_ptr: *const f64,
            out_ptr: *mut f64,
            forward: c_int,
            nthreads: usize,
        );
        fn pfft_c2c_1d_f32(
            n: usize,
            in_ptr: *const f32,
            out_ptr: *mut f32,
            forward: c_int,
            nthreads: usize,
        );
        fn pfft_r2c_1d_f64(n: usize, in_ptr: *const f64, out_ptr: *mut f64, nthreads: usize);
        fn pfft_c2c_2d_f64(
            rows: usize,
            cols: usize,
            in_ptr: *const f64,
            out_ptr: *mut f64,
            forward: c_int,
            nthreads: usize,
        );
        fn pfft_c2c_batch_f64(
            batch: usize,
            n: usize,
            in_ptr: *const f64,
            out_ptr: *mut f64,
            forward: c_int,
            nthreads: usize,
        );
        fn pfft_c2c_batch_f32(
            batch: usize,
            n: usize,
            in_ptr: *const f32,
            out_ptr: *mut f32,
            forward: c_int,
            nthreads: usize,
        );
    }

    #[inline]
    pub fn c2c_1d_f64(input: &[Complex64], output: &mut [Complex64], nthreads: usize) {
        assert_eq!(input.len(), output.len());
        unsafe {
            pfft_c2c_1d_f64(
                input.len(),
                input.as_ptr().cast(),
                output.as_mut_ptr().cast(),
                1,
                nthreads,
            );
        }
    }

    #[inline]
    pub fn c2c_1d_f32(input: &[Complex32], output: &mut [Complex32], nthreads: usize) {
        assert_eq!(input.len(), output.len());
        unsafe {
            pfft_c2c_1d_f32(
                input.len(),
                input.as_ptr().cast(),
                output.as_mut_ptr().cast(),
                1,
                nthreads,
            );
        }
    }

    #[inline]
    pub fn r2c_1d_f64(input: &[f64], output: &mut [Complex64], nthreads: usize) {
        assert_eq!(output.len(), input.len() / 2 + 1);
        unsafe {
            pfft_r2c_1d_f64(input.len(), input.as_ptr(), output.as_mut_ptr().cast(), nthreads);
        }
    }

    #[inline]
    pub fn c2c_2d_f64(
        rows: usize,
        cols: usize,
        input: &[Complex64],
        output: &mut [Complex64],
        nthreads: usize,
    ) {
        assert_eq!(input.len(), rows * cols);
        assert_eq!(output.len(), rows * cols);
        unsafe {
            pfft_c2c_2d_f64(
                rows,
                cols,
                input.as_ptr().cast(),
                output.as_mut_ptr().cast(),
                1,
                nthreads,
            );
        }
    }

    #[inline]
    pub fn c2c_batch_f64(
        batch: usize,
        n: usize,
        input: &[Complex64],
        output: &mut [Complex64],
        nthreads: usize,
    ) {
        assert_eq!(input.len(), batch * n);
        assert_eq!(output.len(), batch * n);
        unsafe {
            pfft_c2c_batch_f64(
                batch,
                n,
                input.as_ptr().cast(),
                output.as_mut_ptr().cast(),
                1,
                nthreads,
            );
        }
    }

    #[inline]
    pub fn c2c_batch_f32(
        batch: usize,
        n: usize,
        input: &[Complex32],
        output: &mut [Complex32],
        nthreads: usize,
    ) {
        assert_eq!(input.len(), batch * n);
        assert_eq!(output.len(), batch * n);
        unsafe {
            pfft_c2c_batch_f32(
                batch,
                n,
                input.as_ptr().cast(),
                output.as_mut_ptr().cast(),
                1,
                nthreads,
            );
        }
    }
}
