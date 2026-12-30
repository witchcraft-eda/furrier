//! Apple Silicon SME2 streaming-mode `ZA`-tile `MOVA` matrix transpose and `FMOPA` complex
//! small-DFT dispatch, integrated with `cauldrun-scheduler`'s `Sme2Governor` &
//! `Sme2StreamingRegion` for amortized permit leases and zero warm-loop heap allocations.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(all(feature = "simd", feature = "std", target_arch = "aarch64"))]
mod asm_bridge;

#[cfg(all(feature = "simd", feature = "std", target_arch = "aarch64"))]
mod imp {
    use core::any::TypeId;
    use std::sync::OnceLock;

    use broomstick_complex::Complex;
    use broomstick_core::Float;
    #[cfg(not(target_os = "macos"))]
    use cauldrun_scheduler::HardwareTopology;
    use cauldrun_scheduler::{Sme2Governor, Sme2StreamingRegion, try_enter_streaming_region};

    use super::asm_bridge::{
        Sme2BatchDesc, Sme2ColsDesc, fmopa_cols8_f64_asm, fmopa_cols16_f32_asm,
        fmopa_cols16_f64_asm, fmopa_cols32_f32_asm, fmopa_dft8_batch_f64_asm,
        fmopa_dft16_batch_f32_asm, fmopa_dft16_batch_f64_asm, fmopa_dft32_batch_f32_asm,
        fmopa_fft2d_8x8_f64_fused_asm, fmopa_fft2d_16x16_f32_fused_asm, fmopa_fft256_f32_fused_asm,
        transpose_complex_f32_asm, transpose_complex_f64_asm, transpose_real_f32_asm,
        transpose_real_f64_asm, transpose_square_complex_f32_asm, transpose_square_complex_f64_asm,
        transpose_square_real_f32_asm, transpose_square_real_f64_asm,
    };

    /// Minimum element count before invoking SME2 transpose (`smstart`/`smstop` amortization).
    const TRANSPOSE_MIN_ELEMS_F32: usize = 256;
    const TRANSPOSE_MIN_ELEMS_F64: usize = 64;

    /// Minimum batch count before dispatching contiguous batched DFTs to SME2 `FMOPA`.
    const BATCH_MIN_F32: usize = 16;
    const BATCH_MIN_F64: usize = 8;

    /// Minimum column count before dispatching direct 2D column DFTs to SME2 `FMOPA`.
    const COLS_MIN_F32: usize = 16;
    const COLS_MIN_F64: usize = 8;

    #[derive(Clone, Copy, Debug)]
    struct Sme2Features {
        sme2_f32: bool,
        sme2_f64: bool,
        svl_bytes: usize,
    }

    static FEATURES: OnceLock<Sme2Features> = OnceLock::new();

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            old: *mut core::ffi::c_void,
            len: *mut usize,
            new: *mut core::ffi::c_void,
            new_len: usize,
        ) -> core::ffi::c_int;
    }

    #[cfg(target_os = "macos")]
    fn sysctl_u32(name: &core::ffi::CStr) -> Option<u32> {
        let mut value = 0u32;
        let mut len = core::mem::size_of_val(&value);

        // SAFETY: `name` is NUL-terminated, `value` and `len` are valid writable storage,
        // and `new == null` requests a read-only sysctl query.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u32).cast(),
                &mut len,
                core::ptr::null_mut(),
                0,
            )
        };

        (rc == 0 && len == 4).then_some(value)
    }

    #[cfg(target_os = "macos")]
    fn detect_features() -> Sme2Features {
        if std::env::var_os("FURRIER_DISABLE_SME2").is_some_and(|v| v != "0" && !v.is_empty()) {
            return Sme2Features {
                sme2_f32: false,
                sme2_f64: false,
                svl_bytes: 0,
            };
        }

        let has_sme = sysctl_u32(c"hw.optional.arm.FEAT_SME") == Some(1);
        let has_sme2 = sysctl_u32(c"hw.optional.arm.FEAT_SME2") == Some(1);
        let has_f64 = sysctl_u32(c"hw.optional.arm.FEAT_SME_F64F64") == Some(1);
        let svl_bytes = sysctl_u32(c"hw.optional.arm.sme_max_svl_b").unwrap_or(0) as usize;
        let svl_ok = svl_bytes == 64;

        let sme2_f32 = has_sme && has_sme2 && svl_ok;
        let sme2_f64 = sme2_f32 && has_f64;

        if sme2_f32 {
            // Prime global Sme2Governor & static DFT tables during one-time detection so
            // subsequent warm-loop calls perform strictly zero heap allocations.
            let _ = Sme2Governor::global();
            let _ = dft_tables();
        }

        Sme2Features {
            sme2_f32,
            sme2_f64,
            svl_bytes,
        }
    }

    #[cfg(not(target_os = "macos"))]
    fn detect_features() -> Sme2Features {
        if std::env::var_os("FURRIER_DISABLE_SME2").is_some_and(|v| v != "0" && !v.is_empty()) {
            return Sme2Features {
                sme2_f32: false,
                sme2_f64: false,
                svl_bytes: 0,
            };
        }

        let topo = HardwareTopology::detect();
        let sme2_f32 = topo.has_sme && topo.has_sme2;
        let sme2_f64 = sme2_f32 && topo.has_sme_f64;

        if sme2_f32 {
            let _ = Sme2Governor::global();
            let _ = dft_tables();
        }

        Sme2Features {
            sme2_f32,
            sme2_f64,
            svl_bytes: if sme2_f32 { 64 } else { 0 },
        }
    }

    #[inline]
    fn features() -> Sme2Features {
        *FEATURES.get_or_init(detect_features)
    }

    /// 64-byte-aligned static DFT matrices (`C = cos(2*pi*k*n/N)`, `S = +sin(2*pi*k*n/N)`) and
    /// `W_256` inter-factor twiddles stored inline in `.bss` (zero heap allocations).
    #[repr(C, align(64))]
    struct Sme2DftTables {
        w8_f64_cos: [f64; 64],
        w8_f64_sin: [f64; 64],
        w16_f64_cos: [f64; 256],
        w16_f64_sin: [f64; 256],
        w16_f32_cos: [f32; 256],
        w16_f32_sin: [f32; 256],
        w32_f32_cos: [f32; 1024],
        w32_f32_sin: [f32; 1024],
        tw256_f32_re: [f32; 256],
        tw256_f32_im: [f32; 256],
    }

    static DFT_TABLES: OnceLock<Sme2DftTables> = OnceLock::new();

    fn build_dft_tables() -> Sme2DftTables {
        let mut t = Sme2DftTables {
            w8_f64_cos: [0.0; 64],
            w8_f64_sin: [0.0; 64],
            w16_f64_cos: [0.0; 256],
            w16_f64_sin: [0.0; 256],
            w16_f32_cos: [0.0; 256],
            w16_f32_sin: [0.0; 256],
            w32_f32_cos: [0.0; 1024],
            w32_f32_sin: [0.0; 1024],
            tw256_f32_re: [0.0; 256],
            tw256_f32_im: [0.0; 256],
        };

        for n in 0..8usize {
            for k in 0..8usize {
                let turns = 2.0 * (((k * n) % 8) as f64) / 8.0;
                let (s, c) = turns.sin_cos_pi();
                t.w8_f64_cos[n * 8 + k] = c;
                t.w8_f64_sin[n * 8 + k] = s;
            }
        }

        for n in 0..16usize {
            for k in 0..16usize {
                let turns = 2.0 * (((k * n) % 16) as f64) / 16.0;
                let (s, c) = turns.sin_cos_pi();
                t.w16_f64_cos[n * 16 + k] = c;
                t.w16_f64_sin[n * 16 + k] = s;
                t.w16_f32_cos[n * 16 + k] = c as f32;
                t.w16_f32_sin[n * 16 + k] = s as f32;
            }
        }

        for n in 0..32usize {
            for k in 0..32usize {
                let turns = 2.0 * (((k * n) % 32) as f64) / 32.0;
                let (s, c) = turns.sin_cos_pi();
                t.w32_f32_cos[n * 32 + k] = c as f32;
                t.w32_f32_sin[n * 32 + k] = s as f32;
            }
        }

        for k1 in 0..16usize {
            for i2 in 0..16usize {
                let turns = -2.0 * (((k1 * i2) % 256) as f64) / 256.0;
                let (s, c) = turns.sin_cos_pi();
                t.tw256_f32_re[k1 * 16 + i2] = c as f32;
                t.tw256_f32_im[k1 * 16 + i2] = s as f32;
            }
        }

        t
    }

    #[inline]
    fn dft_tables() -> &'static Sme2DftTables {
        DFT_TABLES.get_or_init(build_dft_tables)
    }

    /// Return `true` when Apple/ARM `FEAT_SME2` with 512-bit SVL is active on this CPU.
    #[inline]
    pub fn sme2_available() -> bool {
        features().sme2_f32
    }

    /// Return `true` when Apple/ARM `FEAT_SME2` + `FEAT_SME_F64F64` with 512-bit SVL is active.
    #[inline]
    pub fn sme2_f64_available() -> bool {
        features().sme2_f64
    }

    /// Return the detected SME streaming vector length in bytes (`64` on Apple M4/M5/M6, `0` if unavailable).
    #[inline]
    pub fn sme2_svl_bytes() -> usize {
        features().svl_bytes
    }

    /// Attempt to enter a thread-local `cauldrun-scheduler` [`Sme2StreamingRegion`] without
    /// blocking, amortizing `Sme2Governor` permit acquisition across a fused multi-kernel chain.
    ///
    /// Returns `None` when SME2 is unavailable or all cluster SME2 permits are currently busy
    /// (signaling the caller to spill cleanly onto per-core NEON).
    #[inline]
    pub(crate) fn try_enter_region() -> Option<Sme2StreamingRegion<'static>> {
        if !sme2_available() {
            return None;
        }

        try_enter_streaming_region()
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` out-of-place real `f32` strided transpose.
    ///
    /// # Safety
    /// Caller upholds all raw strided transpose pointer bounds and non-overlap requirements.
    #[inline]
    pub(crate) unsafe fn try_transpose_real_f32(
        src: *const f32,
        src_stride: usize,
        dst: *mut f32,
        dst_stride: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        if rows.saturating_mul(cols) < TRANSPOSE_MIN_ELEMS_F32 || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `sme2_available()` verified FEAT_SME2 + SVL=64; caller upholds pointer bounds.
        unsafe { transpose_real_f32_asm(src, src_stride, dst, dst_stride, rows, cols) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` in-place square real `f32` transpose.
    #[inline]
    pub(crate) fn try_transpose_square_real_f32(data: &mut [f32], n: usize) -> bool {
        if n < 16 || data.len() < n.saturating_mul(n) || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `data.len() >= n * n` checked above and SME2 verified.
        unsafe { transpose_square_real_f32_asm(data.as_mut_ptr(), n) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` out-of-place `Complex<f32>` strided transpose.
    ///
    /// # Safety
    /// Caller upholds all raw strided transpose pointer bounds and non-overlap requirements.
    #[inline]
    pub(crate) unsafe fn try_transpose_complex_f32(
        src: *const Complex<f32>,
        src_stride: usize,
        dst: *mut Complex<f32>,
        dst_stride: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        if rows.saturating_mul(cols) < TRANSPOSE_MIN_ELEMS_F32 || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `sme2_available()` verified FEAT_SME2 + SVL=64; caller upholds pointer bounds.
        unsafe { transpose_complex_f32_asm(src, src_stride, dst, dst_stride, rows, cols) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` in-place square `Complex<f32>` transpose.
    #[inline]
    pub(crate) fn try_transpose_square_complex_f32(data: &mut [Complex<f32>], n: usize) -> bool {
        if n < 16 || data.len() < n.saturating_mul(n) || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `data.len() >= n * n` checked above and SME2 verified.
        unsafe { transpose_square_complex_f32_asm(data.as_mut_ptr(), n) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` out-of-place real `f64` strided transpose.
    ///
    /// # Safety
    /// Caller upholds all raw strided transpose pointer bounds and non-overlap requirements.
    #[inline]
    pub(crate) unsafe fn try_transpose_real_f64(
        src: *const f64,
        src_stride: usize,
        dst: *mut f64,
        dst_stride: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        if rows.saturating_mul(cols) < TRANSPOSE_MIN_ELEMS_F64 || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `sme2_available()` verified FEAT_SME2 + SVL=64 (64-bit ld1d/mova/st1d are base SME).
        unsafe { transpose_real_f64_asm(src, src_stride, dst, dst_stride, rows, cols) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` in-place square real `f64` transpose.
    #[inline]
    pub(crate) fn try_transpose_square_real_f64(data: &mut [f64], n: usize) -> bool {
        if n < 8 || data.len() < n.saturating_mul(n) || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `data.len() >= n * n` checked above and SME2 verified.
        unsafe { transpose_square_real_f64_asm(data.as_mut_ptr(), n) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` out-of-place `Complex<f64>` strided transpose.
    ///
    /// # Safety
    /// Caller upholds all raw strided transpose pointer bounds and non-overlap requirements.
    #[inline]
    pub(crate) unsafe fn try_transpose_complex_f64(
        src: *const Complex<f64>,
        src_stride: usize,
        dst: *mut Complex<f64>,
        dst_stride: usize,
        rows: usize,
        cols: usize,
    ) -> bool {
        if rows.saturating_mul(cols) < TRANSPOSE_MIN_ELEMS_F64 || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `sme2_available()` verified FEAT_SME2 + SVL=64; caller upholds pointer bounds.
        unsafe { transpose_complex_f64_asm(src, src_stride, dst, dst_stride, rows, cols) != 0 }
    }

    /// Attempt hardware SME2 `ZA`-tile `MOVA` in-place square `Complex<f64>` transpose.
    #[inline]
    pub(crate) fn try_transpose_square_complex_f64(data: &mut [Complex<f64>], n: usize) -> bool {
        if n < 8 || data.len() < n.saturating_mul(n) || !sme2_available() {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: `data.len() >= n * n` checked above and SME2 verified.
        unsafe { transpose_square_complex_f64_asm(data.as_mut_ptr(), n) != 0 }
    }

    /// Attempt SME2 `FMOPA` batched row-major small-DFT (`N in {16, 32}` for `f32`,
    /// `N in {8, 16}` for `f64`) across `batch` rows with stride `row_stride >= len`.
    #[inline]
    pub(crate) fn try_fft_batch_strided<F: Float>(
        data: &mut [Complex<F>],
        len: usize,
        row_stride: usize,
        batch: usize,
        inverse: bool,
        scale: Option<F>,
    ) -> bool {
        if batch == 0 || row_stride < len {
            return false;
        }

        let required = (batch - 1).saturating_mul(row_stride).saturating_add(len);
        if data.len() < required {
            return false;
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            if !matches!(len, 16 | 32) || batch < BATCH_MIN_F32 || !sme2_available() {
                return false;
            }

            let Some(_region) = try_enter_streaming_region() else {
                return false;
            };

            let tables = dft_tables();
            let (w_cos, w_sin) = if len == 16 {
                (tables.w16_f32_cos.as_ptr(), tables.w16_f32_sin.as_ptr())
            } else {
                (tables.w32_f32_cos.as_ptr(), tables.w32_f32_sin.as_ptr())
            };

            let desc = Sme2BatchDesc::<f32> {
                data: data.as_mut_ptr().cast::<Complex<f32>>(),
                row_stride,
                batch,
                w_cos,
                w_sin,
                inverse: usize::from(inverse),
                apply_scale: usize::from(scale.is_some()),
                scale: scale.map_or(1.0_f32, |s| s.to_f64() as f32),
            };

            // SAFETY: `TypeId` proves `F == f32`, bounds verified above, and SME2 verified.
            let ok = unsafe {
                if len == 16 {
                    fmopa_dft16_batch_f32_asm(&desc)
                } else {
                    fmopa_dft32_batch_f32_asm(&desc)
                }
            };

            return ok != 0;
        }

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            if !matches!(len, 8 | 16) || batch < BATCH_MIN_F64 || !sme2_f64_available() {
                return false;
            }

            let Some(_region) = try_enter_streaming_region() else {
                return false;
            };

            let tables = dft_tables();
            let (w_cos, w_sin) = if len == 8 {
                (tables.w8_f64_cos.as_ptr(), tables.w8_f64_sin.as_ptr())
            } else {
                (tables.w16_f64_cos.as_ptr(), tables.w16_f64_sin.as_ptr())
            };

            let desc = Sme2BatchDesc::<f64> {
                data: data.as_mut_ptr().cast::<Complex<f64>>(),
                row_stride,
                batch,
                w_cos,
                w_sin,
                inverse: usize::from(inverse),
                apply_scale: usize::from(scale.is_some()),
                scale: scale.map_or(1.0_f64, Float::to_f64),
            };

            // SAFETY: `TypeId` proves `F == f64`, bounds verified above, and SME2+F64 verified.
            let ok = unsafe {
                if len == 8 {
                    fmopa_dft8_batch_f64_asm(&desc)
                } else {
                    fmopa_dft16_batch_f64_asm(&desc)
                }
            };

            return ok != 0;
        }

        false
    }

    /// Attempt direct zero-transpose SME2 `FMOPA` column DFT (`rows in {16, 32}` for `f32`,
    /// `rows in {8, 16}` for `f64`) over a row-major `rows x cols` grid, with optional fused
    /// real/imag twiddle planes and/or output scaling.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn try_fft_cols_direct<F: Float>(
        data: &mut [Complex<F>],
        rows: usize,
        cols: usize,
        row_stride: usize,
        tw_re: Option<&[F]>,
        tw_im: Option<&[F]>,
        tw_stride: usize,
        inverse: bool,
        scale: Option<F>,
    ) -> bool {
        if cols == 0 || row_stride < cols {
            return false;
        }

        let required = rows
            .saturating_sub(1)
            .saturating_mul(row_stride)
            .saturating_add(cols);
        if data.len() < required {
            return false;
        }

        if let (Some(tr), Some(ti)) = (tw_re, tw_im) {
            let tw_req = rows
                .saturating_sub(1)
                .saturating_mul(tw_stride)
                .saturating_add(cols);
            if tw_stride < cols || tr.len() < tw_req || ti.len() < tw_req {
                return false;
            }
        }

        if TypeId::of::<F>() == TypeId::of::<f32>() {
            if !matches!(rows, 16 | 32) || cols < COLS_MIN_F32 || !sme2_available() {
                return false;
            }

            let Some(_region) = try_enter_streaming_region() else {
                return false;
            };

            let tables = dft_tables();
            let (w_cos, w_sin) = if rows == 16 {
                (tables.w16_f32_cos.as_ptr(), tables.w16_f32_sin.as_ptr())
            } else {
                (tables.w32_f32_cos.as_ptr(), tables.w32_f32_sin.as_ptr())
            };

            let (tr_ptr, ti_ptr) = match (tw_re, tw_im) {
                (Some(tr), Some(ti)) => (tr.as_ptr().cast::<f32>(), ti.as_ptr().cast::<f32>()),
                _ => (core::ptr::null(), core::ptr::null()),
            };

            let desc = Sme2ColsDesc::<f32> {
                data: data.as_mut_ptr().cast::<Complex<f32>>(),
                row_stride,
                cols,
                w_cos,
                w_sin,
                tw_re: tr_ptr,
                tw_im: ti_ptr,
                tw_stride,
                inverse: usize::from(inverse),
                apply_scale: usize::from(scale.is_some()),
                scale: scale.map_or(1.0_f32, |s| s.to_f64() as f32),
            };

            // SAFETY: `TypeId` proves `F == f32`, buffer & twiddle bounds verified, SME2 verified.
            let ok = unsafe {
                if rows == 16 {
                    fmopa_cols16_f32_asm(&desc)
                } else {
                    fmopa_cols32_f32_asm(&desc)
                }
            };

            return ok != 0;
        }

        if TypeId::of::<F>() == TypeId::of::<f64>() {
            if !matches!(rows, 8 | 16) || cols < COLS_MIN_F64 || !sme2_f64_available() {
                return false;
            }

            let Some(_region) = try_enter_streaming_region() else {
                return false;
            };

            let tables = dft_tables();
            let (w_cos, w_sin) = if rows == 8 {
                (tables.w8_f64_cos.as_ptr(), tables.w8_f64_sin.as_ptr())
            } else {
                (tables.w16_f64_cos.as_ptr(), tables.w16_f64_sin.as_ptr())
            };

            let (tr_ptr, ti_ptr) = match (tw_re, tw_im) {
                (Some(tr), Some(ti)) => (tr.as_ptr().cast::<f64>(), ti.as_ptr().cast::<f64>()),
                _ => (core::ptr::null(), core::ptr::null()),
            };

            let desc = Sme2ColsDesc::<f64> {
                data: data.as_mut_ptr().cast::<Complex<f64>>(),
                row_stride,
                cols,
                w_cos,
                w_sin,
                tw_re: tr_ptr,
                tw_im: ti_ptr,
                tw_stride,
                inverse: usize::from(inverse),
                apply_scale: usize::from(scale.is_some()),
                scale: scale.map_or(1.0_f64, Float::to_f64),
            };

            // SAFETY: `TypeId` proves `F == f64`, buffer & twiddle bounds verified, SME2+F64 verified.
            let ok = unsafe {
                if rows == 8 {
                    fmopa_cols8_f64_asm(&desc)
                } else {
                    fmopa_cols16_f64_asm(&desc)
                }
            };

            return ok != 0;
        }

        false
    }

    /// Single-`smstart`/`smstop` in-`ZA` fused `16x16` Bailey 4-step `N = 256` `Complex<f32>` FFT
    /// (in-place when `input.is_none()`, out-of-place when `input.is_some()`).
    #[inline]
    pub(crate) fn try_fft_256_fused<F: Float>(
        input: Option<&[Complex<F>]>,
        dst: &mut [Complex<F>],
        inverse: bool,
        scale: Option<F>,
    ) -> bool {
        if TypeId::of::<F>() != TypeId::of::<f32>() || dst.len() < 256 || !sme2_available() {
            return false;
        }

        if let Some(src) = input
            && src.len() < 256
        {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        let tables = dft_tables();
        let src_ptr = input
            .map_or(dst.as_ptr(), |s| s.as_ptr())
            .cast::<Complex<f32>>();
        let dst_ptr = dst.as_mut_ptr().cast::<Complex<f32>>();
        let flags = usize::from(inverse) | (usize::from(scale.is_some()) << 1);
        let scale_bits = scale.map_or(1.0_f32, |s| s.to_f64() as f32).to_bits();

        // SAFETY: `TypeId` proves `F == f32`, `src`/`dst` each span >= 256 elements, SME2 verified.
        unsafe {
            fmopa_fft256_f32_fused_asm(
                src_ptr,
                dst_ptr,
                tables.w16_f32_cos.as_ptr(),
                tables.w16_f32_sin.as_ptr(),
                tables.tw256_f32_re.as_ptr(),
                tables.tw256_f32_im.as_ptr(),
                flags,
                scale_bits,
            ) != 0
        }
    }

    /// Single-`smstart`/`smstop` in-`ZA` fused 2D FFT (`16x16` `f32` or `8x8` `f64`).
    #[inline]
    pub(crate) fn try_fft2d_fused<F: Float>(
        data: &mut [Complex<F>],
        rows: usize,
        cols: usize,
        inverse: bool,
        scale: Option<F>,
    ) -> bool {
        if TypeId::of::<F>() == TypeId::of::<f32>()
            && rows == 16
            && cols == 16
            && data.len() >= 256
            && sme2_available()
        {
            let Some(_region) = try_enter_streaming_region() else {
                return false;
            };

            let tables = dft_tables();
            let flags = usize::from(inverse) | (usize::from(scale.is_some()) << 1);
            let scale_bits = scale.map_or(1.0_f32, |s| s.to_f64() as f32).to_bits();

            // SAFETY: `TypeId` proves `F == f32`, `data.len() >= 256`, SME2 verified.
            return unsafe {
                fmopa_fft2d_16x16_f32_fused_asm(
                    data.as_mut_ptr().cast::<Complex<f32>>(),
                    tables.w16_f32_cos.as_ptr(),
                    tables.w16_f32_sin.as_ptr(),
                    flags,
                    scale_bits,
                ) != 0
            };
        }

        if TypeId::of::<F>() == TypeId::of::<f64>()
            && rows == 8
            && cols == 8
            && data.len() >= 64
            && sme2_f64_available()
        {
            let Some(_region) = try_enter_streaming_region() else {
                return false;
            };

            let tables = dft_tables();
            let flags = usize::from(inverse) | (usize::from(scale.is_some()) << 1);
            let scale_bits = scale.map_or(1.0_f64, Float::to_f64).to_bits();

            // SAFETY: `TypeId` proves `F == f64`, `data.len() >= 64`, SME2+F64 verified.
            return unsafe {
                fmopa_fft2d_8x8_f64_fused_asm(
                    data.as_mut_ptr().cast::<Complex<f64>>(),
                    tables.w8_f64_cos.as_ptr(),
                    tables.w8_f64_sin.as_ptr(),
                    flags,
                    scale_bits,
                ) != 0
            };
        }

        false
    }

    // ---- Benchmark & verification helpers (explicitly bypass automatic threshold heuristics) ----

    /// Unconditionally invoke the SME2 `ZA`-tile `MOVA` complex strided transpose when available.
    pub fn bench_transpose_complex_f64(
        src: &[Complex<f64>],
        dst: &mut [Complex<f64>],
        rows: usize,
        cols: usize,
    ) -> bool {
        if !sme2_available() || src.len() < rows * cols || dst.len() < rows * cols {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: slice lengths verified above and SME2 verified.
        unsafe {
            transpose_complex_f64_asm(src.as_ptr(), cols, dst.as_mut_ptr(), rows, rows, cols) != 0
        }
    }

    /// Unconditionally invoke the SME2 `ZA`-tile `MOVA` complex `f32` strided transpose when available.
    pub fn bench_transpose_complex_f32(
        src: &[Complex<f32>],
        dst: &mut [Complex<f32>],
        rows: usize,
        cols: usize,
    ) -> bool {
        if !sme2_available() || src.len() < rows * cols || dst.len() < rows * cols {
            return false;
        }

        let Some(_region) = try_enter_streaming_region() else {
            return false;
        };

        // SAFETY: slice lengths verified above and SME2 verified.
        unsafe {
            transpose_complex_f32_asm(src.as_ptr(), cols, dst.as_mut_ptr(), rows, rows, cols) != 0
        }
    }

    /// Unconditionally invoke the SME2 `FMOPA` batched small-DFT (`N in {8, 16}` for `f64`,
    /// `N in {16, 32}` for `f32`) when available.
    pub fn bench_fmopa_batch<F: Float>(
        data: &mut [Complex<F>],
        len: usize,
        batch: usize,
        inverse: bool,
        scale: Option<F>,
    ) -> bool {
        try_fft_batch_strided(data, len, len, batch, inverse, scale)
    }

    /// Unconditionally invoke the SME2 `FMOPA` fused `N = 256` `Complex<f32>` Bailey 4-step FFT.
    pub fn bench_fmopa_fft256_f32(
        data: &mut [Complex<f32>],
        inverse: bool,
        scale: Option<f32>,
    ) -> bool {
        try_fft_256_fused(None, data, inverse, scale)
    }
}

#[cfg(not(all(feature = "simd", feature = "std", target_arch = "aarch64")))]
mod imp {
    use broomstick_complex::Complex;
    use broomstick_core::Float;

    /// Always `false` on non-AArch64 or `#![no_std]` builds.
    #[inline]
    pub const fn sme2_available() -> bool {
        false
    }

    /// Always `false` on non-AArch64 or `#![no_std]` builds.
    #[inline]
    pub const fn sme2_f64_available() -> bool {
        false
    }

    /// Always `0` on non-AArch64 or `#![no_std]` builds.
    #[inline]
    pub const fn sme2_svl_bytes() -> usize {
        0
    }

    #[cfg(feature = "std")]
    #[inline]
    pub(crate) const fn try_enter_region()
    -> Option<cauldrun_scheduler::Sme2StreamingRegion<'static>> {
        None
    }

    #[cfg(not(feature = "std"))]
    #[inline]
    pub(crate) const fn try_enter_region() -> Option<()> {
        None
    }

    #[inline]
    pub(crate) fn try_fft_batch_strided<F: Float>(
        _data: &mut [Complex<F>],
        _len: usize,
        _row_stride: usize,
        _batch: usize,
        _inverse: bool,
        _scale: Option<F>,
    ) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn try_fft_cols_direct<F: Float>(
        _data: &mut [Complex<F>],
        _rows: usize,
        _cols: usize,
        _row_stride: usize,
        _tw_re: Option<&[F]>,
        _tw_im: Option<&[F]>,
        _tw_stride: usize,
        _inverse: bool,
        _scale: Option<F>,
    ) -> bool {
        false
    }

    #[inline]
    pub(crate) fn try_fft_256_fused<F: Float>(
        _input: Option<&[Complex<F>]>,
        _dst: &mut [Complex<F>],
        _inverse: bool,
        _scale: Option<F>,
    ) -> bool {
        false
    }

    #[inline]
    pub(crate) fn try_fft2d_fused<F: Float>(
        _data: &mut [Complex<F>],
        _rows: usize,
        _cols: usize,
        _inverse: bool,
        _scale: Option<F>,
    ) -> bool {
        false
    }

    /// Always `false` on non-AArch64 or `#![no_std]` builds.
    pub fn bench_transpose_complex_f64(
        _src: &[Complex<f64>],
        _dst: &mut [Complex<f64>],
        _rows: usize,
        _cols: usize,
    ) -> bool {
        false
    }

    /// Always `false` on non-AArch64 or `#![no_std]` builds.
    pub fn bench_transpose_complex_f32(
        _src: &[Complex<f32>],
        _dst: &mut [Complex<f32>],
        _rows: usize,
        _cols: usize,
    ) -> bool {
        false
    }

    /// Always `false` on non-AArch64 or `#![no_std]` builds.
    pub fn bench_fmopa_batch<F: Float>(
        _data: &mut [Complex<F>],
        _len: usize,
        _batch: usize,
        _inverse: bool,
        _scale: Option<F>,
    ) -> bool {
        false
    }

    /// Always `false` on non-AArch64 or `#![no_std]` builds.
    pub fn bench_fmopa_fft256_f32(
        _data: &mut [Complex<f32>],
        _inverse: bool,
        _scale: Option<f32>,
    ) -> bool {
        false
    }
}

pub use imp::{
    bench_fmopa_batch, bench_fmopa_fft256_f32, bench_transpose_complex_f32,
    bench_transpose_complex_f64, sme2_available, sme2_f64_available, sme2_svl_bytes,
};

#[cfg(all(feature = "simd", feature = "std", target_arch = "aarch64"))]
pub(crate) use imp::{
    try_transpose_complex_f32, try_transpose_complex_f64, try_transpose_real_f32,
    try_transpose_real_f64, try_transpose_square_complex_f32, try_transpose_square_complex_f64,
    try_transpose_square_real_f32, try_transpose_square_real_f64,
};

pub(crate) use imp::{
    try_enter_region, try_fft_256_fused, try_fft_batch_strided, try_fft_cols_direct,
    try_fft2d_fused,
};

#[cfg(test)]
mod tests;
