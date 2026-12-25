//! C-ABI adapter exposing zero-allocation-per-execution `furrier` plans for upstream
//! `FFTW/benchfft` (`benchmarks/benchfft/doit.c`) and C/C++ benchmark harnesses.
//!
//! Build the static archive with:
//! `cargo build --release -p furrier-benchfft` (from `furrier/benchmarks/`),
//! producing `target/release/libfurrier_benchfft.a`.

use std::ffi::c_int;
use std::slice;

use furrier_core::{
    Complex, Complex32, Complex64, Direction, FftPlan, FftPlan2D, Float, MemBuffer, MemStack,
    RfftPlan, RfftPlan2D,
};

/// Transform kind matching `furrier_benchfft.h`.
pub const FURRIER_KIND_C2C: c_int = 0;
pub const FURRIER_KIND_R2C: c_int = 1;
pub const FURRIER_KIND_C2R: c_int = 2;

enum PlanInner<F: Float> {
    C2C1D {
        plan: FftPlan<F>,
        dir: Direction,
    },
    C2C2D {
        plan: FftPlan2D<F>,
        dir: Direction,
    },
    R2C1D {
        plan: RfftPlan<F>,
    },
    C2R1D {
        plan: RfftPlan<F>,
    },
    R2C2D {
        plan: RfftPlan2D<F>,
    },
    C2R2D {
        plan: RfftPlan2D<F>,
    },
}

struct PlanHandle<F: Float> {
    inner: PlanInner<F>,
    scratch: MemBuffer,
}

impl<F: Float> PlanHandle<F> {
    fn create(kind: c_int, rank: c_int, n0: usize, n1: usize, sign: c_int) -> Option<Box<Self>> {
        let dir = if sign < 0 {
            Direction::Forward
        } else {
            Direction::Inverse
        };
        let (inner, req) = match (kind, rank) {
            (FURRIER_KIND_C2C, 1) => {
                let plan = FftPlan::<F>::new(n0).ok()?;
                let req = plan.scratch_req();
                (PlanInner::C2C1D { plan, dir }, req)
            }
            (FURRIER_KIND_C2C, 2) => {
                let plan = FftPlan2D::<F>::new(n0, n1).ok()?;
                let req = plan.scratch_req();
                (PlanInner::C2C2D { plan, dir }, req)
            }
            (FURRIER_KIND_R2C, 1) => {
                let plan = RfftPlan::<F>::new(n0).ok()?;
                let req = plan.forward_scratch_req();
                (PlanInner::R2C1D { plan }, req)
            }
            (FURRIER_KIND_C2R, 1) => {
                let plan = RfftPlan::<F>::new(n0).ok()?;
                let req = plan.inverse_scratch_req();
                (PlanInner::C2R1D { plan }, req)
            }
            (FURRIER_KIND_R2C, 2) => {
                let plan = RfftPlan2D::<F>::new(n0, n1).ok()?;
                let req = plan.forward_scratch_req();
                (PlanInner::R2C2D { plan }, req)
            }
            (FURRIER_KIND_C2R, 2) => {
                let plan = RfftPlan2D::<F>::new(n0, n1).ok()?;
                let req = plan.inverse_scratch_req();
                (PlanInner::C2R2D { plan }, req)
            }
            _ => return None,
        };
        Some(Box::new(Self {
            inner,
            scratch: MemBuffer::new(req),
        }))
    }

    unsafe fn execute(&mut self, in_ptr: *const F, out_ptr: *mut F) -> c_int {
        if in_ptr.is_null() || out_ptr.is_null() {
            return -1;
        }
        let stack = MemStack::new(&mut self.scratch);
        let res = match &self.inner {
            PlanInner::C2C1D { plan, dir } => {
                let len = plan.len();
                let out_c = unsafe { slice::from_raw_parts_mut(out_ptr.cast::<Complex<F>>(), len) };
                if !std::ptr::eq(in_ptr, out_ptr as *const F) {
                    let in_c = unsafe { slice::from_raw_parts(in_ptr.cast::<Complex<F>>(), len) };
                    out_c.copy_from_slice(in_c);
                }
                plan.process_with_stack(out_c, *dir, stack)
            }
            PlanInner::C2C2D { plan, dir } => {
                let len = plan.len();
                let out_c = unsafe { slice::from_raw_parts_mut(out_ptr.cast::<Complex<F>>(), len) };
                if !std::ptr::eq(in_ptr, out_ptr as *const F) {
                    let in_c = unsafe { slice::from_raw_parts(in_ptr.cast::<Complex<F>>(), len) };
                    out_c.copy_from_slice(in_c);
                }
                plan.process_with_stack(out_c, *dir, stack)
            }
            PlanInner::R2C1D { plan } => {
                let in_r = unsafe { slice::from_raw_parts(in_ptr, plan.len()) };
                let out_c = unsafe {
                    slice::from_raw_parts_mut(out_ptr.cast::<Complex<F>>(), plan.spectrum_len())
                };
                plan.forward_with_stack(in_r, out_c, stack)
            }
            PlanInner::C2R1D { plan } => {
                let in_c = unsafe {
                    slice::from_raw_parts(in_ptr.cast::<Complex<F>>(), plan.spectrum_len())
                };
                let out_r = unsafe { slice::from_raw_parts_mut(out_ptr, plan.len()) };
                plan.inverse_with_stack(in_c, out_r, stack)
            }
            PlanInner::R2C2D { plan } => {
                let (rows, cols) = plan.shape();
                let (sr, sc) = plan.spectrum_shape();
                let in_r = unsafe { slice::from_raw_parts(in_ptr, rows * cols) };
                let out_c =
                    unsafe { slice::from_raw_parts_mut(out_ptr.cast::<Complex<F>>(), sr * sc) };
                plan.forward_with_stack(in_r, out_c, stack)
            }
            PlanInner::C2R2D { plan } => {
                let (rows, cols) = plan.shape();
                let (sr, sc) = plan.spectrum_shape();
                let in_c =
                    unsafe { slice::from_raw_parts(in_ptr.cast::<Complex<F>>(), sr * sc) };
                let out_r = unsafe { slice::from_raw_parts_mut(out_ptr, rows * cols) };
                plan.inverse_with_stack(in_c, out_r, stack)
            }
        };
        if res.is_ok() { 0 } else { -2 }
    }
}

/// Opaque double-precision (`f64`) furrier FFT plan handle.
#[repr(C)]
pub struct FurrierPlanF64 {
    _private: [u8; 0],
}

/// Opaque single-precision (`f32`) furrier FFT plan handle.
#[repr(C)]
pub struct FurrierPlanF32 {
    _private: [u8; 0],
}

#[unsafe(no_mangle)]
pub extern "C" fn furrier_benchfft_version() -> *const std::ffi::c_char {
    c"0.1.0".as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn furrier_plan_create_f64(
    kind: c_int,
    rank: c_int,
    n0: usize,
    n1: usize,
    sign: c_int,
) -> *mut FurrierPlanF64 {
    match PlanHandle::<f64>::create(kind, rank, n0, n1, sign) {
        Some(boxed) => Box::into_raw(boxed).cast::<FurrierPlanF64>(),
        None => std::ptr::null_mut(),
    }
}

/// Execute a `f64` plan previously created by [`furrier_plan_create_f64`].
///
/// # Safety
///
/// `plan` must be null or a valid pointer returned by [`furrier_plan_create_f64`] not yet destroyed;
/// `in_ptr` and `out_ptr` must be valid for the plan's input/output element counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn furrier_plan_execute_f64(
    plan: *mut FurrierPlanF64,
    in_ptr: *const f64,
    out_ptr: *mut f64,
) -> c_int {
    if plan.is_null() {
        return -1;
    }
    let handle = unsafe { &mut *plan.cast::<PlanHandle<f64>>() };
    unsafe { handle.execute(in_ptr, out_ptr) }
}

/// Destroy a `f64` plan previously created by [`furrier_plan_create_f64`].
///
/// # Safety
///
/// `plan` must be null or a unique, still-live pointer returned by [`furrier_plan_create_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn furrier_plan_destroy_f64(plan: *mut FurrierPlanF64) {
    if !plan.is_null() {
        unsafe { drop(Box::from_raw(plan.cast::<PlanHandle<f64>>())) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn furrier_plan_create_f32(
    kind: c_int,
    rank: c_int,
    n0: usize,
    n1: usize,
    sign: c_int,
) -> *mut FurrierPlanF32 {
    match PlanHandle::<f32>::create(kind, rank, n0, n1, sign) {
        Some(boxed) => Box::into_raw(boxed).cast::<FurrierPlanF32>(),
        None => std::ptr::null_mut(),
    }
}

/// Execute a `f32` plan previously created by [`furrier_plan_create_f32`].
///
/// # Safety
///
/// `plan` must be null or a valid pointer returned by [`furrier_plan_create_f32`] not yet destroyed;
/// `in_ptr` and `out_ptr` must be valid for the plan's input/output element counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn furrier_plan_execute_f32(
    plan: *mut FurrierPlanF32,
    in_ptr: *const f32,
    out_ptr: *mut f32,
) -> c_int {
    if plan.is_null() {
        return -1;
    }
    let handle = unsafe { &mut *plan.cast::<PlanHandle<f32>>() };
    unsafe { handle.execute(in_ptr, out_ptr) }
}

/// Destroy a `f32` plan previously created by [`furrier_plan_create_f32`].
///
/// # Safety
///
/// `plan` must be null or a unique, still-live pointer returned by [`furrier_plan_create_f32`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn furrier_plan_destroy_f32(plan: *mut FurrierPlanF32) {
    if !plan.is_null() {
        unsafe { drop(Box::from_raw(plan.cast::<PlanHandle<f32>>())) };
    }
}

const _: () = {
    assert!(std::mem::size_of::<Complex64>() == 2 * std::mem::size_of::<f64>());
    assert!(std::mem::size_of::<Complex32>() == 2 * std::mem::size_of::<f32>());
};
