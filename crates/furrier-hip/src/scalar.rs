//! Sealed scalar abstraction unifying native `FP32` (`f32`), ~48-bit double-single (`f64` on
//! RDNA GPUs), and native IEEE-754 `FP64` (`f64` on CDNA GPUs) across all `furrier-hip` plans,
//! plus IEEE-754 binary16 (`u16`) conversion helpers for `FP16` GPU FFT plans.
#![deny(unsafe_op_in_unsafe_fn)]

use broomstick_complex::{Complex, Complex32, Complex64};
use broomstick_core::Float;
use cauldrun_hip::{
    HipBuffer, HipContext, HipError, HipFp64Preference, PinnedHostBuffer, c64_to_dsc, f64_to_ds,
};
pub use furrier_core::{
    complex32_to_f16_bits, f16_bits_to_complex32, f16_bits_to_f32, f32_to_f16_bits,
};

use crate::kernels::GpuPrecision;

/// Requested GPU arithmetic precision for `furrier-hip` plans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HipFftPrecision {
    /// Automatic selection based on scalar type and GPU architecture:
    /// - `f32` plans use native `FP32`,
    /// - `f64` plans use ~48-bit `ds_float2` on RDNA GPUs (where hardware `FP64` is throttled)
    ///   and native IEEE-754 `FP64` on CDNA (`gfx9*`) GPUs.
    #[default]
    Auto,
    /// Force ~48-bit double-single (`float2(hi, lo)`) arithmetic (valid for `f64` plans).
    DoubleSingle,
    /// Force native IEEE-754 `FP64` arithmetic on GPU (valid for `f64` plans).
    NativeFp64,
}

#[inline]
fn fast_f64_to_ds(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = if hi.is_finite() {
        (x - f64::from(hi)) as f32
    } else {
        0.0
    };
    [hi, lo]
}

mod sealed {
    use super::*;

    pub(crate) trait Sealed: Float + Sized + 'static {
        const LABEL: &'static str;

        fn resolve_precision(ctx: &HipContext, req: HipFftPrecision) -> GpuPrecision;

        fn pack_complex_pinned(
            prec: GpuPrecision,
            src: &[Complex<Self>],
            dst: &mut PinnedHostBuffer,
        );
        fn unpack_complex_pinned(
            prec: GpuPrecision,
            src: &PinnedHostBuffer,
            dst: &mut [Complex<Self>],
        );
        fn pack_real_pinned(prec: GpuPrecision, src: &[Self], dst: &mut PinnedHostBuffer);
        fn unpack_real_pinned(prec: GpuPrecision, src: &PinnedHostBuffer, dst: &mut [Self]);

        fn upload_complex_table(
            ctx: &HipContext,
            prec: GpuPrecision,
            vals: &[(f64, f64)],
        ) -> Result<HipBuffer, HipError>;

        fn upload_real_table(
            ctx: &HipContext,
            prec: GpuPrecision,
            vals: &[f64],
        ) -> Result<HipBuffer, HipError>;

        fn scale_components(s: f64) -> (f32, f32, f64) {
            let [hi, lo] = f64_to_ds(s);
            (hi, lo, s)
        }
    }

    impl Sealed for f32 {
        const LABEL: &'static str = "f32";

        #[inline]
        fn resolve_precision(_ctx: &HipContext, _req: HipFftPrecision) -> GpuPrecision {
            GpuPrecision::Fp32
        }

        fn pack_complex_pinned(
            _prec: GpuPrecision,
            src: &[Complex<f32>],
            dst: &mut PinnedHostBuffer,
        ) {
            const {
                assert!(size_of::<Complex32>() == size_of::<[f32; 2]>());
                assert!(align_of::<Complex32>() == align_of::<[f32; 2]>());
            }
            let out = dst.as_mut_slice::<[f32; 2]>(src.len());
            // SAFETY: `Complex32` is `#[repr(C)] { re: f32, im: f32 }`, identical to `[f32; 2]`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().cast::<[f32; 2]>(),
                    out.as_mut_ptr(),
                    src.len(),
                );
            }
        }

        fn unpack_complex_pinned(
            _prec: GpuPrecision,
            src: &PinnedHostBuffer,
            dst: &mut [Complex<f32>],
        ) {
            let inp = src.as_slice::<[f32; 2]>(dst.len());
            // SAFETY: `Complex32` is `#[repr(C)] { re: f32, im: f32 }`, identical to `[f32; 2]`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    inp.as_ptr().cast::<Complex32>(),
                    dst.as_mut_ptr(),
                    dst.len(),
                );
            }
        }

        fn pack_real_pinned(_prec: GpuPrecision, src: &[f32], dst: &mut PinnedHostBuffer) {
            dst.as_mut_slice::<f32>(src.len()).copy_from_slice(src);
        }

        fn unpack_real_pinned(_prec: GpuPrecision, src: &PinnedHostBuffer, dst: &mut [f32]) {
            dst.copy_from_slice(src.as_slice::<f32>(dst.len()));
        }

        fn upload_complex_table(
            ctx: &HipContext,
            _prec: GpuPrecision,
            vals: &[(f64, f64)],
        ) -> Result<HipBuffer, HipError> {
            let host: Vec<[f32; 2]> = if vals.is_empty() {
                vec![[0.0, 0.0]]
            } else {
                vals.iter()
                    .map(|&(re, im)| [re as f32, im as f32])
                    .collect()
            };
            ctx.upload_device(&host)
        }

        fn upload_real_table(
            ctx: &HipContext,
            _prec: GpuPrecision,
            vals: &[f64],
        ) -> Result<HipBuffer, HipError> {
            let host: Vec<f32> = if vals.is_empty() {
                vec![0.0]
            } else {
                vals.iter().map(|&v| v as f32).collect()
            };
            ctx.upload_device(&host)
        }
    }

    impl Sealed for f64 {
        const LABEL: &'static str = "f64";

        #[inline]
        fn resolve_precision(ctx: &HipContext, req: HipFftPrecision) -> GpuPrecision {
            match req {
                HipFftPrecision::Auto => match ctx.fp64_preference() {
                    HipFp64Preference::NativeFp64 => GpuPrecision::Fp64,
                    HipFp64Preference::DoubleSingle => GpuPrecision::DoubleSingle,
                },
                HipFftPrecision::DoubleSingle => GpuPrecision::DoubleSingle,
                HipFftPrecision::NativeFp64 => GpuPrecision::Fp64,
            }
        }

        fn pack_complex_pinned(
            prec: GpuPrecision,
            src: &[Complex<f64>],
            dst: &mut PinnedHostBuffer,
        ) {
            match prec {
                GpuPrecision::DoubleSingle => {
                    let out = dst.as_mut_slice::<[f32; 4]>(src.len());
                    for (slot, z) in out.iter_mut().zip(src.iter()) {
                        let [r0, r1] = fast_f64_to_ds(z.re);
                        let [i0, i1] = fast_f64_to_ds(z.im);
                        *slot = [r0, r1, i0, i1];
                    }
                }
                GpuPrecision::Fp64 => {
                    const {
                        assert!(size_of::<Complex64>() == size_of::<[f64; 2]>());
                        assert!(align_of::<Complex64>() == align_of::<[f64; 2]>());
                    }
                    let out = dst.as_mut_slice::<[f64; 2]>(src.len());
                    // SAFETY: `Complex64` is `#[repr(C)] { re: f64, im: f64 }`, identical to `[f64; 2]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.as_ptr().cast::<[f64; 2]>(),
                            out.as_mut_ptr(),
                            src.len(),
                        );
                    }
                }
                GpuPrecision::Fp32 => unreachable!(),
            }
        }

        fn unpack_complex_pinned(
            prec: GpuPrecision,
            src: &PinnedHostBuffer,
            dst: &mut [Complex<f64>],
        ) {
            match prec {
                GpuPrecision::DoubleSingle => {
                    let inp = src.as_slice::<[f32; 4]>(dst.len());
                    for (slot, &raw) in dst.iter_mut().zip(inp.iter()) {
                        *slot = Complex64::new(
                            f64::from(raw[0]) + f64::from(raw[1]),
                            f64::from(raw[2]) + f64::from(raw[3]),
                        );
                    }
                }
                GpuPrecision::Fp64 => {
                    let inp = src.as_slice::<[f64; 2]>(dst.len());
                    // SAFETY: `Complex64` is `#[repr(C)] { re: f64, im: f64 }`, identical to `[f64; 2]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            inp.as_ptr().cast::<Complex64>(),
                            dst.as_mut_ptr(),
                            dst.len(),
                        );
                    }
                }
                GpuPrecision::Fp32 => unreachable!(),
            }
        }

        fn pack_real_pinned(prec: GpuPrecision, src: &[f64], dst: &mut PinnedHostBuffer) {
            match prec {
                GpuPrecision::DoubleSingle => {
                    let out = dst.as_mut_slice::<[f32; 2]>(src.len());
                    for (slot, &v) in out.iter_mut().zip(src.iter()) {
                        *slot = fast_f64_to_ds(v);
                    }
                }
                GpuPrecision::Fp64 => {
                    dst.as_mut_slice::<f64>(src.len()).copy_from_slice(src);
                }
                GpuPrecision::Fp32 => unreachable!(),
            }
        }

        fn unpack_real_pinned(prec: GpuPrecision, src: &PinnedHostBuffer, dst: &mut [f64]) {
            match prec {
                GpuPrecision::DoubleSingle => {
                    let inp = src.as_slice::<[f32; 2]>(dst.len());
                    for (slot, &raw) in dst.iter_mut().zip(inp.iter()) {
                        *slot = f64::from(raw[0]) + f64::from(raw[1]);
                    }
                }
                GpuPrecision::Fp64 => {
                    dst.copy_from_slice(src.as_slice::<f64>(dst.len()));
                }
                GpuPrecision::Fp32 => unreachable!(),
            }
        }

        fn upload_complex_table(
            ctx: &HipContext,
            prec: GpuPrecision,
            vals: &[(f64, f64)],
        ) -> Result<HipBuffer, HipError> {
            match prec {
                GpuPrecision::DoubleSingle => {
                    let host: Vec<[f32; 4]> = if vals.is_empty() {
                        vec![[0.0; 4]]
                    } else {
                        vals.iter().map(|&(re, im)| c64_to_dsc(re, im)).collect()
                    };
                    ctx.upload_device(&host)
                }
                GpuPrecision::Fp64 => {
                    let host: Vec<[f64; 2]> = if vals.is_empty() {
                        vec![[0.0, 0.0]]
                    } else {
                        vals.iter().map(|&(re, im)| [re, im]).collect()
                    };
                    ctx.upload_device(&host)
                }
                GpuPrecision::Fp32 => unreachable!(),
            }
        }

        fn upload_real_table(
            ctx: &HipContext,
            prec: GpuPrecision,
            vals: &[f64],
        ) -> Result<HipBuffer, HipError> {
            match prec {
                GpuPrecision::DoubleSingle => {
                    let host: Vec<[f32; 2]> = if vals.is_empty() {
                        vec![[0.0, 0.0]]
                    } else {
                        vals.iter().map(|&v| f64_to_ds(v)).collect()
                    };
                    ctx.upload_device(&host)
                }
                GpuPrecision::Fp64 => {
                    let host: Vec<f64> = if vals.is_empty() {
                        vec![0.0]
                    } else {
                        vals.to_vec()
                    };
                    ctx.upload_device(&host)
                }
                GpuPrecision::Fp32 => unreachable!(),
            }
        }
    }
}

/// Scalar precision supported by AMD HIP GPU FFT plans:
/// - `f32`: native single-precision FP32 (`float2`).
/// - `f64`: ~48-bit `ds_float2` by default on RDNA GPUs (or native `FP64` on CDNA / explicit request).
///
/// Sealed and implemented only for `f32` and `f64`.
#[allow(private_bounds)]
pub trait HipScalar: Float + sealed::Sealed + 'static {}

impl HipScalar for f32 {}
impl HipScalar for f64 {}

/// Upload a slice of complex values `src` into a VRAM [`HipBuffer`] (`dst`) using `ws`'s pinned
/// DMA buffer and stream, automatically encoding `f64` for the device's active precision
/// (`DoubleSingle` on RDNA or `Fp64` on CDNA).
///
/// # Errors
///
/// Returns [`crate::HipFftError`] if `dst` is too small or DMA upload fails.
pub fn upload_complex_device<S: HipScalar>(
    src: &[Complex<S>],
    dst: &mut HipBuffer,
    ws: &mut crate::HipWorkspace,
) -> Result<(), crate::HipFftError> {
    let prec = S::resolve_precision(ws.context(), HipFftPrecision::Auto);
    let need = src
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if dst.logical_bytes() < need {
        return Err(HipError::InvalidArgument {
            message: format!(
                "HipBuffer too small for complex upload ({} < {need} bytes)",
                dst.logical_bytes()
            ),
        }
        .into());
    }

    if src.is_empty() {
        return Ok(());
    }

    let (flight, pin_in, _pin_out, _dev_p, _dev_s, _scr) = ws.acquire_io(need, 1, 1, 1, 0)?;
    S::pack_complex_pinned(prec, src, pin_in);
    // SAFETY: `pin_in` and `dst` are validated >= `need` bytes and live through `synchronize()`.
    unsafe {
        flight.upload_async(pin_in, dst, need)?;
    }
    flight.synchronize()?;
    Ok(())
}

/// Download complex values from a VRAM [`HipBuffer`] (`src`) into `dst` using `ws`'s pinned DMA
/// buffer and stream.
///
/// # Errors
///
/// Returns [`crate::HipFftError`] if `src` is too small or DMA download fails.
pub fn download_complex_device<S: HipScalar>(
    src: &HipBuffer,
    dst: &mut [Complex<S>],
    ws: &mut crate::HipWorkspace,
) -> Result<(), crate::HipFftError> {
    let prec = S::resolve_precision(ws.context(), HipFftPrecision::Auto);
    let need = dst
        .len()
        .checked_mul(prec.complex_bytes())
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if src.logical_bytes() < need {
        return Err(HipError::InvalidArgument {
            message: format!(
                "HipBuffer too small for complex download ({} < {need} bytes)",
                src.logical_bytes()
            ),
        }
        .into());
    }

    if dst.is_empty() {
        return Ok(());
    }

    let (flight, _pin_in, pin_out, _dev_p, _dev_s, _scr) = ws.acquire_io(1, need, 1, 1, 0)?;
    // SAFETY: `src` and `pin_out` are validated >= `need` bytes and live through `synchronize()`.
    unsafe {
        flight.download_async(src, pin_out, need)?;
    }
    flight.synchronize()?;
    S::unpack_complex_pinned(prec, pin_out, dst);
    Ok(())
}

/// Upload a slice of real values `src` into a VRAM [`HipBuffer`] (`dst`) using `ws`.
///
/// # Errors
///
/// Returns [`crate::HipFftError`] if `dst` is too small or DMA upload fails.
pub fn upload_real_device<S: HipScalar>(
    src: &[S],
    dst: &mut HipBuffer,
    ws: &mut crate::HipWorkspace,
) -> Result<(), crate::HipFftError> {
    let prec = S::resolve_precision(ws.context(), HipFftPrecision::Auto);
    let need = src
        .len()
        .checked_mul(prec.real_bytes())
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if dst.logical_bytes() < need {
        return Err(HipError::InvalidArgument {
            message: format!(
                "HipBuffer too small for real upload ({} < {need} bytes)",
                dst.logical_bytes()
            ),
        }
        .into());
    }

    if src.is_empty() {
        return Ok(());
    }

    let (flight, pin_in, _pin_out, _dev_p, _dev_s, _scr) = ws.acquire_io(need, 1, 1, 1, 0)?;
    S::pack_real_pinned(prec, src, pin_in);
    // SAFETY: `pin_in` and `dst` are validated >= `need` bytes and live through `synchronize()`.
    unsafe {
        flight.upload_async(pin_in, dst, need)?;
    }
    flight.synchronize()?;
    Ok(())
}

/// Download real values from a VRAM [`HipBuffer`] (`src`) into `dst` using `ws`.
///
/// # Errors
///
/// Returns [`crate::HipFftError`] if `src` is too small or DMA download fails.
pub fn download_real_device<S: HipScalar>(
    src: &HipBuffer,
    dst: &mut [S],
    ws: &mut crate::HipWorkspace,
) -> Result<(), crate::HipFftError> {
    let prec = S::resolve_precision(ws.context(), HipFftPrecision::Auto);
    let need = dst
        .len()
        .checked_mul(prec.real_bytes())
        .ok_or(furrier_core::FftError::SizeOverflow)?;

    if src.logical_bytes() < need {
        return Err(HipError::InvalidArgument {
            message: format!(
                "HipBuffer too small for real download ({} < {need} bytes)",
                src.logical_bytes()
            ),
        }
        .into());
    }

    if dst.is_empty() {
        return Ok(());
    }

    let (flight, _pin_in, pin_out, _dev_p, _dev_s, _scr) = ws.acquire_io(1, need, 1, 1, 0)?;
    // SAFETY: `src` and `pin_out` are validated >= `need` bytes and live through `synchronize()`.
    unsafe {
        flight.download_async(src, pin_out, need)?;
    }
    flight.synchronize()?;
    S::unpack_real_pinned(prec, pin_out, dst);
    Ok(())
}

/// Upload non-uniform `f64` coordinates into `ws`'s pooled primary VRAM buffer and return
/// `(flight, dev_x, dev_scratch)` for zero-alloc steady-state HIP device NUFFT calls.
///
/// # Errors
///
/// Returns [`crate::HipFftError`] on overflow or DMA upload failure.
pub fn upload_f64_coords_and_scratch<'w>(
    coords: &[f64],
    scratch_bytes: usize,
    ws: &'w mut crate::HipWorkspace,
) -> Result<
    (
        &'w cauldrun_hip::HipFlight,
        &'w HipBuffer,
        &'w mut HipBuffer,
    ),
    crate::HipFftError,
> {
    let x_bytes = coords
        .len()
        .checked_mul(size_of::<f64>())
        .ok_or(furrier_core::FftError::SizeOverflow)?;
    let (flight, pin_in, _pin_out, dev_x, _dev_s, scratch) =
        ws.acquire_io(x_bytes.max(1), 1, x_bytes.max(1), 1, scratch_bytes.max(1))?;
    let scratch = scratch.expect("NUFFT device scratch");

    if !coords.is_empty() {
        pin_in
            .as_mut_slice::<f64>(coords.len())
            .copy_from_slice(coords);
        // SAFETY: `pin_in` and `dev_x` are >= `x_bytes` and synchronized before `pin_in` reuse.
        unsafe {
            flight.upload_async(pin_in, dev_x, x_bytes)?;
        }
        flight.synchronize()?;
    }

    Ok((flight, dev_x, scratch))
}
