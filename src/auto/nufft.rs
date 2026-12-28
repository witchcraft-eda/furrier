use std::fmt;
use std::vec;

use crate::core::{Complex, Direction, NufftOptions, NufftPlan1D};

#[cfg(feature = "parallel")]
use crate::parallel::{
    DispatchOptions, WorkScheduler, par_nufft_1d_type1_with, par_nufft_1d_type2_with,
};

#[cfg(feature = "metal")]
use crate::metal::MetalNufftPlan1D;

#[cfg(feature = "hip")]
use crate::hip::{HipNufftPlan1D, upload_f64_coords_and_scratch};

use super::workspace::host_validate_bytes;
use super::{AutoBackend, AutoDeviceBuffer, AutoError, AutoScalar, AutoWorkspace, SpectralEngine};

// ============================================================================
// AutoNufftPlan1D<F>: Backend-neutral 1D Non-Uniform FFT (Types 1 & 2)
// ============================================================================

enum AutoNufftInner<F: AutoScalar> {
    Cpu(NufftPlan1D<F>),
    #[cfg(feature = "parallel")]
    Parallel(NufftPlan1D<F>, DispatchOptions),
    #[cfg(feature = "metal")]
    Metal(MetalNufftPlan1D<F>),
    #[cfg(feature = "hip")]
    Hip(HipNufftPlan1D<F>, HipNufftPlan1D<F>),
}

/// Unified backend-neutral 1D Non-Uniform FFT plan supporting Type-1 (`NU -> U`) and Type-2
/// (`U -> NU`) transforms across Apple Metal, AMD HIP, multi-core CPU, and SIMD CPU.
pub struct AutoNufftPlan1D<F: AutoScalar> {
    num_modes: usize,
    backend: AutoBackend,
    inner: AutoNufftInner<F>,
}

impl<F: AutoScalar> fmt::Debug for AutoNufftPlan1D<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoNufftPlan1D")
            .field("num_modes", &self.num_modes)
            .field("backend", &self.backend)
            .finish()
    }
}

impl<F: AutoScalar> AutoNufftPlan1D<F> {
    /// Construct a 1D NUFFT plan for `num_modes` centered modes using `engine` (`points_hint = num_modes`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `num_modes == 0`, `options` is invalid, or backend setup fails.
    pub fn new(
        num_modes: usize,
        options: NufftOptions,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        Self::with_points_hint(num_modes, num_modes, options, engine)
    }

    /// Construct a 1D NUFFT plan sized for `points_hint` non-uniform samples.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] if `num_modes == 0`, `options` is invalid, or backend setup fails.
    pub fn with_points_hint(
        num_modes: usize,
        points_hint: usize,
        options: NufftOptions,
        engine: &SpectralEngine,
    ) -> Result<Self, AutoError> {
        let work = num_modes.max(points_hint);
        let backend = engine.select_backend_for::<F>(work)?;

        let inner = match backend {
            AutoBackend::Cpu => AutoNufftInner::Cpu(NufftPlan1D::<F>::new(num_modes, options)?),
            #[cfg(feature = "parallel")]
            AutoBackend::Parallel => AutoNufftInner::Parallel(
                NufftPlan1D::<F>::new(num_modes, options)?,
                engine.dispatch_options(),
            ),
            #[cfg(not(feature = "parallel"))]
            AutoBackend::Parallel => unreachable!("validated by select_backend"),
            #[cfg(feature = "metal")]
            AutoBackend::Metal => {
                AutoNufftInner::Metal(MetalNufftPlan1D::<F>::new(num_modes, options)?)
            }
            #[cfg(not(feature = "metal"))]
            AutoBackend::Metal => unreachable!("validated by select_backend"),
            #[cfg(feature = "hip")]
            AutoBackend::Hip => {
                let fwd = HipNufftPlan1D::<F>::new(num_modes, -1)?;
                let inv = HipNufftPlan1D::<F>::new(num_modes, 1)?;
                AutoNufftInner::Hip(fwd, inv)
            }
            #[cfg(not(feature = "hip"))]
            AutoBackend::Hip => unreachable!("validated by select_backend"),
        };

        Ok(Self {
            num_modes,
            backend,
            inner,
        })
    }

    /// Number of centered uniform Fourier modes.
    #[must_use]
    #[inline]
    pub const fn num_modes(&self) -> usize {
        self.num_modes
    }

    /// Active execution backend.
    #[must_use]
    #[inline]
    pub const fn backend(&self) -> AutoBackend {
        self.backend
    }

    /// Execute 1D Type-1 NUFFT into `modes_out` reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend error.
    pub fn type1_into_with(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        modes_out: &mut [Complex<F>],
        direction: Direction,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoNufftInner::Cpu(p) => {
                p.type1_with(x, strengths, modes_out, direction, ws.cpu_mut())?;
            }
            #[cfg(feature = "parallel")]
            AutoNufftInner::Parallel(p, opts) => {
                par_nufft_1d_type1_with(
                    WorkScheduler::global(),
                    p,
                    x,
                    strengths,
                    modes_out,
                    direction,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoNufftInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.type1_with(x, strengths, modes_out, direction, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoNufftInner::Hip(fwd, inv) => {
                let x64 = F::to_f64_cow(x);
                let plan = if direction == Direction::Forward {
                    fwd
                } else {
                    inv
                };
                let hws = ws.hip_mut(plan.context())?;
                plan.type1_with(&x64, strengths, modes_out, hws)?;
            }
        }

        Ok(())
    }

    /// Execute 1D Type-1 NUFFT (non-uniform points `x` in `[-pi, pi)` -> `num_modes` uniform modes).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend error.
    pub fn type1(
        &self,
        x: &[F],
        strengths: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, AutoError> {
        let mut modes = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
        let mut ws = AutoWorkspace::new();
        self.type1_into_with(x, strengths, &mut modes, direction, &mut ws)?;
        Ok(modes)
    }

    /// Execute 1D Type-2 NUFFT into `out` reusing pooled buffers in `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend error.
    pub fn type2_into_with(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        out: &mut [Complex<F>],
        direction: Direction,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match &self.inner {
            AutoNufftInner::Cpu(p) => {
                p.type2_with(x, modes, out, direction, ws.cpu_mut())?;
            }
            #[cfg(feature = "parallel")]
            AutoNufftInner::Parallel(p, opts) => {
                par_nufft_1d_type2_with(
                    WorkScheduler::global(),
                    p,
                    x,
                    modes,
                    out,
                    direction,
                    ws.cpu_mut(),
                    opts.clone(),
                )?;
            }
            #[cfg(feature = "metal")]
            AutoNufftInner::Metal(p) => {
                let mws = ws.metal_mut(p.context());
                p.type2_with(x, modes, out, direction, mws)?;
            }
            #[cfg(feature = "hip")]
            AutoNufftInner::Hip(fwd, inv) => {
                let x64 = F::to_f64_cow(x);
                let plan = if direction == Direction::Forward {
                    fwd
                } else {
                    inv
                };
                let hws = ws.hip_mut(plan.context())?;
                plan.type2_with(modes, &x64, out, hws)?;
            }
        }

        Ok(())
    }

    /// Execute 1D Type-2 NUFFT (`num_modes` uniform modes -> non-uniform evaluation targets `x`).
    ///
    /// # Errors
    ///
    /// Returns [`AutoError`] on mismatched lengths or backend error.
    pub fn type2(
        &self,
        x: &[F],
        modes: &[Complex<F>],
        direction: Direction,
    ) -> Result<Vec<Complex<F>>, AutoError> {
        let mut out = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
        let mut ws = AutoWorkspace::new();
        self.type2_into_with(x, modes, &mut out, direction, &mut ws)?;
        Ok(out)
    }

    /// Execute 1D Type-1 NUFFT directly on resident [`AutoDeviceBuffer`]s reusing pooled buffers
    /// in `ws` with zero host copy of `strengths` or `modes_out` on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying backend error.
    pub fn type1_device_with(
        &self,
        x: &[F],
        strengths: &AutoDeviceBuffer,
        modes_out: &mut AutoDeviceBuffer,
        direction: Direction,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, strengths, modes_out) {
            (
                AutoNufftInner::Cpu(_),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(mbytes),
            ) => {
                let s_need = host_validate_bytes(sbytes, x.len(), size_of::<Complex<F>>())?;
                let m_need = host_validate_bytes(mbytes, self.num_modes, size_of::<Complex<F>>())?;
                let mut host_s = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
                let mut host_m = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
                F::read_complex_le(&sbytes[..s_need], &mut host_s);
                self.type1_into_with(x, &host_s, &mut host_m, direction, ws)?;
                F::write_complex_le(&host_m, &mut mbytes[..m_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoNufftInner::Parallel(_, _),
                AutoDeviceBuffer::Host(sbytes),
                AutoDeviceBuffer::Host(mbytes),
            ) => {
                let s_need = host_validate_bytes(sbytes, x.len(), size_of::<Complex<F>>())?;
                let m_need = host_validate_bytes(mbytes, self.num_modes, size_of::<Complex<F>>())?;
                let mut host_s = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
                let mut host_m = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
                F::read_complex_le(&sbytes[..s_need], &mut host_s);
                self.type1_into_with(x, &host_s, &mut host_m, direction, ws)?;
                F::write_complex_le(&host_m, &mut mbytes[..m_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoNufftInner::Metal(p),
                AutoDeviceBuffer::Metal(sbuf),
                AutoDeviceBuffer::Metal(mbuf),
            ) => {
                let mws = ws.metal_mut(p.context());
                p.type1_shared_with(x, sbuf, mbuf, direction, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (
                AutoNufftInner::Hip(fwd, inv),
                AutoDeviceBuffer::Hip(sbuf),
                AutoDeviceBuffer::Hip(mbuf),
            ) => {
                let plan = if direction == Direction::Forward {
                    fwd
                } else {
                    inv
                };
                let x64 = F::to_f64_cow(x);
                let sb = plan.device_scratch_bytes();
                let hws = ws.hip_mut(plan.context())?;
                let (flight, dev_x, scratch) = upload_f64_coords_and_scratch(&x64, sb, hws)?;
                plan.type1_device(dev_x, sbuf, x.len(), mbuf, scratch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoNufftPlan1D::type1_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute 1D Type-1 NUFFT writing modes directly into a resident [`AutoDeviceBuffer`].
    ///
    /// # Errors
    ///
    /// See [`Self::type1_device_with`].
    pub fn type1_device(
        &self,
        x: &[F],
        strengths: &AutoDeviceBuffer,
        modes_out: &mut AutoDeviceBuffer,
        direction: Direction,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.type1_device_with(x, strengths, modes_out, direction, &mut ws)
    }

    /// Execute 1D Type-2 NUFFT directly between resident [`AutoDeviceBuffer`]s reusing pooled
    /// buffers in `ws` with zero host copies of spectral modes or evaluations on GPU backends.
    ///
    /// # Errors
    ///
    /// Returns [`AutoError::UnsupportedBackend`] if plan and buffer backends do not match, or
    /// the underlying backend error.
    pub fn type2_device_with(
        &self,
        x: &[F],
        modes: &AutoDeviceBuffer,
        out: &mut AutoDeviceBuffer,
        direction: Direction,
        ws: &mut AutoWorkspace,
    ) -> Result<(), AutoError> {
        match (&self.inner, modes, out) {
            (
                AutoNufftInner::Cpu(_),
                AutoDeviceBuffer::Host(mbytes),
                AutoDeviceBuffer::Host(obytes),
            ) => {
                let m_need = host_validate_bytes(mbytes, self.num_modes, size_of::<Complex<F>>())?;
                let o_need = host_validate_bytes(obytes, x.len(), size_of::<Complex<F>>())?;
                let mut host_m = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
                let mut host_o = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
                F::read_complex_le(&mbytes[..m_need], &mut host_m);
                self.type2_into_with(x, &host_m, &mut host_o, direction, ws)?;
                F::write_complex_le(&host_o, &mut obytes[..o_need]);
                Ok(())
            }
            #[cfg(feature = "parallel")]
            (
                AutoNufftInner::Parallel(_, _),
                AutoDeviceBuffer::Host(mbytes),
                AutoDeviceBuffer::Host(obytes),
            ) => {
                let m_need = host_validate_bytes(mbytes, self.num_modes, size_of::<Complex<F>>())?;
                let o_need = host_validate_bytes(obytes, x.len(), size_of::<Complex<F>>())?;
                let mut host_m = vec![Complex::new(F::ZERO, F::ZERO); self.num_modes];
                let mut host_o = vec![Complex::new(F::ZERO, F::ZERO); x.len()];
                F::read_complex_le(&mbytes[..m_need], &mut host_m);
                self.type2_into_with(x, &host_m, &mut host_o, direction, ws)?;
                F::write_complex_le(&host_o, &mut obytes[..o_need]);
                Ok(())
            }
            #[cfg(feature = "metal")]
            (
                AutoNufftInner::Metal(p),
                AutoDeviceBuffer::Metal(mbuf),
                AutoDeviceBuffer::Metal(obuf),
            ) => {
                let mws = ws.metal_mut(p.context());
                p.type2_shared_with(x, mbuf, obuf, direction, mws)?;
                Ok(())
            }
            #[cfg(feature = "hip")]
            (
                AutoNufftInner::Hip(fwd, inv),
                AutoDeviceBuffer::Hip(mbuf),
                AutoDeviceBuffer::Hip(obuf),
            ) => {
                let plan = if direction == Direction::Forward {
                    fwd
                } else {
                    inv
                };
                let x64 = F::to_f64_cow(x);
                let sb = plan.device_scratch_bytes();
                let hws = ws.hip_mut(plan.context())?;
                let (flight, dev_x, scratch) = upload_f64_coords_and_scratch(&x64, sb, hws)?;
                plan.type2_device(mbuf, dev_x, x.len(), obuf, scratch, flight)?;
                Ok(())
            }
            #[cfg(any(feature = "metal", feature = "hip"))]
            _ => Err(AutoError::UnsupportedBackend {
                message: std::format!(
                    "AutoNufftPlan1D::type2_device requires matching plan ({:?}) and buffer backend",
                    self.backend
                ),
            }),
        }
    }

    /// Execute 1D Type-2 NUFFT directly between resident [`AutoDeviceBuffer`]s.
    ///
    /// # Errors
    ///
    /// See [`Self::type2_device_with`].
    pub fn type2_device(
        &self,
        x: &[F],
        modes: &AutoDeviceBuffer,
        out: &mut AutoDeviceBuffer,
        direction: Direction,
    ) -> Result<(), AutoError> {
        let mut ws = AutoWorkspace::new();
        self.type2_device_with(x, modes, out, direction, &mut ws)
    }
}
