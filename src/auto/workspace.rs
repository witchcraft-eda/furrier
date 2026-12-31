use std::fmt;
use std::vec;
use std::vec::Vec;

use crate::core::{Complex, FftError, FftWorkspace};

#[cfg(feature = "metal")]
use crate::metal::{
    MetalContext, MetalFftError, MetalWorkspace, SharedMetalBuffer, download_complex_shared,
    download_real_shared, upload_complex_shared, upload_real_shared,
};

#[cfg(feature = "hip")]
use crate::hip::{
    HipBuffer, HipContext, HipFftError, HipWorkspace, download_complex_device,
    download_real_device, upload_complex_device, upload_real_device,
};

use super::{AutoBackend, AutoError, AutoScalar};

// ============================================================================
// AutoWorkspace: Reusable CPU / Metal / HIP scratch & stream pool
// ============================================================================

/// Backend-neutral grow-only scratch and GPU stream workspace pooling [`FftWorkspace`],
/// `MetalWorkspace` (when `metal` is enabled), and `HipWorkspace` + persistent `HipFlight`
/// (when `hip` is enabled).
///
/// Pass `&mut AutoWorkspace` to `*_with` and `*_device_with` methods on any `Auto*` plan to
/// eliminate steady-state CPU/GPU scratch buffer allocations and `hipStreamCreate` calls.
pub struct AutoWorkspace {
    cpu: FftWorkspace,
    #[cfg(feature = "metal")]
    metal: Option<MetalWorkspace>,
    #[cfg(feature = "hip")]
    hip: Option<HipWorkspace>,
}

impl fmt::Debug for AutoWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoWorkspace")
            .field("cpu_bytes", &self.cpu.capacity_bytes())
            .finish()
    }
}

impl Default for AutoWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoWorkspace {
    /// Create an empty workspace; GPU sub-workspaces initialize lazily on first GPU use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cpu: FftWorkspace::new(),
            #[cfg(feature = "metal")]
            metal: None,
            #[cfg(feature = "hip")]
            hip: None,
        }
    }

    /// Mutably borrow the pooled CPU [`FftWorkspace`].
    #[must_use]
    #[inline]
    pub fn cpu_mut(&mut self) -> &mut FftWorkspace {
        &mut self.cpu
    }

    /// Lazily initialize and mutably borrow the pooled [`MetalWorkspace`] bound to `ctx`.
    #[cfg(feature = "metal")]
    pub fn metal_mut(&mut self, ctx: &'static MetalContext) -> &mut MetalWorkspace {
        let need_reset = self
            .metal
            .as_ref()
            .is_none_or(|ws| !core::ptr::eq(ws.context(), ctx));

        if need_reset {
            self.metal = Some(MetalWorkspace::with_context(ctx));
        }

        self.metal.as_mut().expect("initialized above")
    }

    /// Lazily initialize and mutably borrow the pooled [`HipWorkspace`] (and its persistent
    /// `HipFlight`) bound to `ctx`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::Hip`] if creating the HIP stream/workspace fails.
    #[cfg(feature = "hip")]
    pub fn hip_mut(&mut self, ctx: &'static HipContext) -> Result<&mut HipWorkspace, AutoError> {
        let need_reset = self
            .hip
            .as_ref()
            .is_none_or(|ws| ws.context().device_id() != ctx.device_id());

        if need_reset {
            self.hip = Some(HipWorkspace::with_context(ctx)?);
        }

        Ok(self.hip.as_mut().expect("initialized above"))
    }

    /// Release all pooled GPU buffers (CPU workspace retains its backing allocation).
    pub fn clear_gpu(&mut self) {
        #[cfg(feature = "metal")]
        if let Some(ws) = &mut self.metal {
            ws.clear();
        }

        #[cfg(feature = "hip")]
        if let Some(ws) = &mut self.hip {
            ws.clear();
        }
    }

    /// Hardware GPU elapsed execution time in nanoseconds recorded by the most recent synchronized
    /// Metal or HIP GPU transform executed with this workspace, if available.
    #[must_use]
    pub fn last_gpu_elapsed_ns(&self) -> Option<u64> {
        #[cfg(feature = "metal")]
        if let Some(ns) = self
            .metal
            .as_ref()
            .and_then(MetalWorkspace::last_gpu_elapsed_ns)
        {
            return Some(ns);
        }

        #[cfg(feature = "hip")]
        if let Some(ns) = self
            .hip
            .as_ref()
            .and_then(HipWorkspace::last_gpu_elapsed_ns)
        {
            return Some(ns);
        }

        None
    }
}

// ============================================================================
// AutoDeviceBuffer: zero-copy resident buffer handle across Host / Metal / HIP
// ============================================================================

/// Resident memory buffer handle bridging host slices, Apple Silicon Unified-Memory
/// `SharedMetalBuffer`s, and AMD VRAM `HipBuffer`s for zero-copy multi-pass GPU chaining.
pub enum AutoDeviceBuffer {
    /// Host-resident raw byte buffer (used by `Cpu` and `Parallel` backends).
    Host(Vec<u8>),
    /// Apple Silicon Unified-Memory GPU buffer (zero-copy into `furrier-metal` plans).
    #[cfg(feature = "metal")]
    Metal(SharedMetalBuffer),
    /// AMD ROCm device-resident VRAM buffer (zero-copy into `furrier-hip` plans).
    #[cfg(feature = "hip")]
    Hip(HipBuffer),
}

impl fmt::Debug for AutoDeviceBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoDeviceBuffer")
            .field("backend", &self.backend())
            .field("logical_bytes", &self.logical_bytes())
            .finish()
    }
}

impl AutoDeviceBuffer {
    /// Construct a host-resident buffer initialized to zero bytes.
    #[must_use]
    pub fn new_host(bytes: usize) -> Self {
        Self::Host(vec![0u8; bytes])
    }

    /// Wrap an existing Apple Metal [`SharedMetalBuffer`] with zero copies.
    #[cfg(feature = "metal")]
    #[must_use]
    pub fn from_metal(buf: SharedMetalBuffer) -> Self {
        Self::Metal(buf)
    }

    /// Wrap an existing AMD HIP [`HipBuffer`] with zero copies.
    #[cfg(feature = "hip")]
    #[must_use]
    pub fn from_hip(buf: HipBuffer) -> Self {
        Self::Hip(buf)
    }

    /// Allocate a resident buffer sized for `count` complex elements of precision `F` on `backend`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if `backend` is unavailable, or the backend's
    /// allocation error.
    pub fn alloc_complex<F: AutoScalar>(
        backend: AutoBackend,
        count: usize,
    ) -> Result<Self, AutoError> {
        let len = count.max(1);
        match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                Ok(Self::Host(vec![0u8; len * size_of::<Complex<F>>()]))
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let ctx = MetalContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "Metal device unavailable for AutoDeviceBuffer".into(),
                })?;
                let elem_bytes = if size_of::<F>() == 8 {
                    size_of::<[f32; 4]>()
                } else {
                    size_of::<[f32; 2]>()
                };
                let buf = ctx
                    .alloc_shared_bytes(len * elem_bytes)
                    .map_err(MetalFftError::from)?;
                Ok(Self::Metal(buf))
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => Err(AutoError::UnsupportedBackend {
                message: "metal feature is not enabled".into(),
            }),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer".into(),
                })?;
                let elem_bytes = size_of::<Complex<F>>();
                let buf = ctx
                    .alloc_device_bytes(len * elem_bytes)
                    .map_err(HipFftError::from)?;
                Ok(Self::Hip(buf))
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => Err(AutoError::UnsupportedBackend {
                message: "hip feature is not enabled".into(),
            }),
        }
    }

    /// Allocate a resident buffer sized for `count` real elements of precision `F` on `backend`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if `backend` is unavailable, or the backend's
    /// allocation error.
    pub fn alloc_real<F: AutoScalar>(
        backend: AutoBackend,
        count: usize,
    ) -> Result<Self, AutoError> {
        let len = count.max(1);
        match backend {
            AutoBackend::Cpu | AutoBackend::Parallel => {
                Ok(Self::Host(vec![0u8; len * size_of::<F>()]))
            }
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                let ctx = MetalContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "Metal device unavailable for AutoDeviceBuffer".into(),
                })?;
                let elem_bytes = if size_of::<F>() == 8 {
                    size_of::<[f32; 2]>()
                } else {
                    size_of::<f32>()
                };
                let buf = ctx
                    .alloc_shared_bytes(len * elem_bytes)
                    .map_err(MetalFftError::from)?;
                Ok(Self::Metal(buf))
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => Err(AutoError::UnsupportedBackend {
                message: "metal feature is not enabled".into(),
            }),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer".into(),
                })?;
                let buf = ctx
                    .alloc_device_bytes(len * size_of::<F>())
                    .map_err(HipFftError::from)?;
                Ok(Self::Hip(buf))
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => Err(AutoError::UnsupportedBackend {
                message: "hip feature is not enabled".into(),
            }),
        }
    }

    /// Backend owning this buffer's storage.
    #[must_use]
    pub const fn backend(&self) -> AutoBackend {
        match self {
            Self::Host(_) => AutoBackend::Cpu,
            #[cfg(feature = "metal")]
            Self::Metal(_) => AutoBackend::Metal,
            #[cfg(feature = "hip")]
            Self::Hip(_) => AutoBackend::Hip,
        }
    }

    /// Logical capacity in bytes.
    #[must_use]
    pub fn logical_bytes(&self) -> usize {
        match self {
            Self::Host(v) => v.len(),
            #[cfg(feature = "metal")]
            Self::Metal(b) => b.logical_bytes(),
            #[cfg(feature = "hip")]
            Self::Hip(b) => b.logical_bytes(),
        }
    }

    /// Borrow the underlying [`SharedMetalBuffer`] if this buffer is Metal-resident.
    #[cfg(feature = "metal")]
    #[must_use]
    pub const fn as_metal(&self) -> Option<&SharedMetalBuffer> {
        match self {
            Self::Metal(b) => Some(b),
            _ => None,
        }
    }

    /// Mutably borrow the underlying [`SharedMetalBuffer`] if this buffer is Metal-resident.
    #[cfg(feature = "metal")]
    #[must_use]
    pub const fn as_metal_mut(&mut self) -> Option<&mut SharedMetalBuffer> {
        match self {
            Self::Metal(b) => Some(b),
            _ => None,
        }
    }

    /// Borrow the underlying [`HipBuffer`] if this buffer is HIP-resident.
    #[cfg(feature = "hip")]
    #[must_use]
    pub const fn as_hip(&self) -> Option<&HipBuffer> {
        match self {
            Self::Hip(b) => Some(b),
            _ => None,
        }
    }

    /// Mutably borrow the underlying [`HipBuffer`] if this buffer is HIP-resident.
    #[cfg(feature = "hip")]
    #[must_use]
    pub const fn as_hip_mut(&mut self) -> Option<&mut HipBuffer> {
        match self {
            Self::Hip(b) => Some(b),
            _ => None,
        }
    }

    /// Upload a complex slice `src` into this resident buffer using pooled staging in `ws`,
    /// automatically handling Host byte layout, Metal double-single (`f64`), and HIP VRAM DMA.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if the buffer is too small or GPU upload fails.
    pub fn upload_complex_with<F: AutoScalar>(
        &mut self,
        src: &[Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "hip"))]
        let _ = ws;

        match self {
            Self::Host(bytes) => {
                let need = src
                    .len()
                    .checked_mul(size_of::<Complex<F>>())
                    .ok_or(FftError::SizeOverflow)?;

                if bytes.len() < need {
                    return Err(FftError::LengthTooSmall {
                        min: need,
                        actual: bytes.len(),
                    }
                    .into());
                }

                F::write_complex_le(src, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            Self::Metal(mbuf) => {
                upload_complex_shared(src, mbuf)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            Self::Hip(hbuf) => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer upload".into(),
                })?;
                let hws = ws.hip_mut(ctx)?;
                upload_complex_device(src, hbuf, hws)?;
                Ok(())
            }
        }
    }

    /// Upload a complex slice `src` into this resident buffer.
    ///
    /// # Errors
    ///
    /// See [`Self::upload_complex_with`].
    pub fn upload_complex<F: AutoScalar>(&mut self, src: &[Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.upload_complex_with(src, &mut ws)
    }

    /// Download complex elements from this resident buffer into `dst` using pooled staging in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if the buffer is too small or GPU download fails.
    pub fn download_complex_with<F: AutoScalar>(
        &self,
        dst: &mut [Complex<F>],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "hip"))]
        let _ = ws;

        match self {
            Self::Host(bytes) => {
                let need = dst
                    .len()
                    .checked_mul(size_of::<Complex<F>>())
                    .ok_or(FftError::SizeOverflow)?;

                if bytes.len() < need {
                    return Err(FftError::LengthTooSmall {
                        min: need,
                        actual: bytes.len(),
                    }
                    .into());
                }

                F::read_complex_le(&bytes[..need], dst);
                Ok(())
            }
            #[cfg(feature = "metal")]
            Self::Metal(mbuf) => {
                download_complex_shared(mbuf, dst)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            Self::Hip(hbuf) => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer download".into(),
                })?;
                let hws = ws.hip_mut(ctx)?;
                download_complex_device(hbuf, dst, hws)?;
                Ok(())
            }
        }
    }

    /// Download complex elements from this resident buffer into `dst`.
    ///
    /// # Errors
    ///
    /// See [`Self::download_complex_with`].
    pub fn download_complex<F: AutoScalar>(&self, dst: &mut [Complex<F>]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.download_complex_with(dst, &mut ws)
    }

    /// Upload a real slice `src` into this resident buffer using pooled staging in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if the buffer is too small or GPU upload fails.
    pub fn upload_real_with<F: AutoScalar>(
        &mut self,
        src: &[F],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "hip"))]
        let _ = ws;

        match self {
            Self::Host(bytes) => {
                let need = src
                    .len()
                    .checked_mul(size_of::<F>())
                    .ok_or(FftError::SizeOverflow)?;

                if bytes.len() < need {
                    return Err(FftError::LengthTooSmall {
                        min: need,
                        actual: bytes.len(),
                    }
                    .into());
                }

                F::write_real_le(src, &mut bytes[..need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            Self::Metal(mbuf) => {
                upload_real_shared(src, mbuf)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            Self::Hip(hbuf) => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer upload".into(),
                })?;
                let hws = ws.hip_mut(ctx)?;
                upload_real_device(src, hbuf, hws)?;
                Ok(())
            }
        }
    }

    /// Upload a real slice `src` into this resident buffer.
    ///
    /// # Errors
    ///
    /// See [`Self::upload_real_with`].
    pub fn upload_real<F: AutoScalar>(&mut self, src: &[F]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.upload_real_with(src, &mut ws)
    }

    /// Download real elements from this resident buffer into `dst` using pooled staging in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if the buffer is too small or GPU download fails.
    pub fn download_real_with<F: AutoScalar>(
        &self,
        dst: &mut [F],
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        #[cfg(not(feature = "hip"))]
        let _ = ws;

        match self {
            Self::Host(bytes) => {
                let need = dst
                    .len()
                    .checked_mul(size_of::<F>())
                    .ok_or(FftError::SizeOverflow)?;

                if bytes.len() < need {
                    return Err(FftError::LengthTooSmall {
                        min: need,
                        actual: bytes.len(),
                    }
                    .into());
                }

                F::read_real_le(&bytes[..need], dst);
                Ok(())
            }
            #[cfg(feature = "metal")]
            Self::Metal(mbuf) => {
                download_real_shared(mbuf, dst)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            Self::Hip(hbuf) => {
                let ctx = HipContext::global().ok_or_else(|| AutoError::UnsupportedBackend {
                    message: "HIP device unavailable for AutoDeviceBuffer download".into(),
                })?;
                let hws = ws.hip_mut(ctx)?;
                download_real_device(hbuf, dst, hws)?;
                Ok(())
            }
        }
    }

    /// Download real elements from this resident buffer into `dst`.
    ///
    /// # Errors
    ///
    /// See [`Self::download_real_with`].
    pub fn download_real<F: AutoScalar>(&self, dst: &mut [F]) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.download_real_with(dst, &mut ws)
    }
}

pub(super) fn host_validate_bytes(
    buf: &[u8],
    elems: usize,
    elem_bytes: usize,
) -> Result<usize, AutoError> {
    let need = elems
        .checked_mul(elem_bytes)
        .ok_or(FftError::SizeOverflow)?;

    if buf.len() < need {
        return Err(FftError::LengthTooSmall {
            min: need,
            actual: buf.len(),
        }
        .into());
    }

    Ok(need)
}
