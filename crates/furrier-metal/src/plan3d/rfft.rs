//! 3D real-to-complex Metal GPU FFT plan (`MetalRfftPlan3D`).

use super::*;

/// Apple Silicon Metal GPU 3D real-to-complex FFT plan over row-major `[d0, d1, d2]` real volumes.
///
/// Maps `[d0, d1, d2]` real inputs to `[d0, d1, d2 / 2 + 1]` Hermitian complex spectra and back
/// inside a single `MTLCommandBuffer`.
pub struct MetalRfftPlan3D<S: MetalScalar> {
    d0: usize,
    d1: usize,
    d2: usize,
    ctx: &'static MetalContext,
    kernels: &'static MetalFftKernels,
    rfft_d2: MetalRfftPlan<S>,
    plan_d1: MetalFftPlan<S>,
    plan_d0: MetalFftPlan<S>,
    _scalar: PhantomData<S>,
}

impl<S: MetalScalar> fmt::Debug for MetalRfftPlan3D<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalRfftPlan3D")
            .field("scalar", &S::LABEL)
            .field("shape", &(self.d0, self.d1, self.d2))
            .field("spectrum_shape", &self.spectrum_shape())
            .finish()
    }
}

impl<S: MetalScalar> MetalRfftPlan3D<S> {
    /// Construct a 3D GPU real-to-complex FFT plan for `(d0, d1, d2)` with all dimensions `>= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if any dimension is `0` or size calculations overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `d0 * d1 * d2` (or an internal FFT length) exceeds
    /// `u32::MAX`, or [`MetalFftError::Metal`] if the Metal device, compute pipelines, or
    /// twiddle buffers are unavailable or fail to initialize.
    pub fn new(d0: usize, d1: usize, d2: usize) -> Result<Self, MetalFftError> {
        if d0 == 0 || d1 == 0 || d2 == 0 {
            return Err(FftError::ZeroLength.into());
        }

        let total = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total)?;

        let ctx = MetalContext::global().ok_or(MetalError::Unavailable)?;
        let kernels = MetalFftKernels::global()?;
        let _ = S::ensure_core(kernels)?;
        let rfft_d2 = MetalRfftPlan::<S>::new(d2)?;
        let plan_d1 = MetalFftPlan::<S>::new(d1)?;
        let plan_d0 = MetalFftPlan::<S>::new(d0)?;

        Ok(Self {
            d0,
            d1,
            d2,
            ctx,
            kernels,
            rfft_d2,
            plan_d1,
            plan_d0,
            _scalar: PhantomData,
        })
    }

    /// Real volume dimensions `(d0, d1, d2)`.
    #[must_use]
    #[inline]
    pub fn shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.d2)
    }

    /// Half-spectrum complex dimensions `(d0, d1, d2 / 2 + 1)`.
    #[must_use]
    #[inline]
    pub fn spectrum_shape(&self) -> (usize, usize, usize) {
        (self.d0, self.d1, self.rfft_d2.spectrum_len())
    }

    /// Borrow the underlying [`MetalContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static MetalContext {
        self.ctx
    }

    #[inline]
    fn needs_transpose(&self) -> bool {
        let spec_d2 = self.rfft_d2.spectrum_len();
        (self.d1 > 1 && spec_d2 > 1) || (self.d0 > 1 && self.d1 * spec_d2 > 1)
    }

    pub(crate) fn checked_scratch_bytes(&self, batch: usize) -> Result<usize, MetalFftError> {
        if batch == 0 {
            return Ok(0);
        }

        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;

        let trans_bytes = if self.needs_transpose() {
            let raw = total_spec
                .checked_mul(S::COMPLEX_BYTES)
                .ok_or(FftError::SizeOverflow)?;
            checked_align_up(raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };

        let b2 = batch
            .checked_mul(self.d0 * self.d1)
            .ok_or(FftError::SizeOverflow)?;
        let b1 = batch
            .checked_mul(self.d0 * spec_d2)
            .ok_or(FftError::SizeOverflow)?;
        let b0 = batch
            .checked_mul(self.d1 * spec_d2)
            .ok_or(FftError::SizeOverflow)?;

        let inner = self
            .rfft_d2
            .checked_scratch_bytes(b2)?
            .max(self.plan_d1.checked_scratch_bytes(b1)?)
            .max(self.plan_d0.checked_scratch_bytes(b0)?);

        trans_bytes
            .checked_add(inner)
            .ok_or(FftError::SizeOverflow.into())
    }

    /// Required scratch buffer size in bytes for [`Self::forward_shared`] and [`Self::inverse_shared`].
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_bytes(batch).unwrap_or(usize::MAX)
    }

    /// Encode batched forward 3D RFFT passes with explicit byte offsets on all buffers.
    pub(crate) fn encode_forward_at<'b>(
        &'b self,
        real_work: (GraphBuffer<'b>, usize),
        spectrum: (GraphBuffer<'b>, usize),
        scratch: (Option<GraphBuffer<'b>>, usize),
        batch: usize,
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let (real_work, real_offset) = real_work;
        let (spectrum, spec_offset) = spectrum;
        let (scratch, scratch_offset) = scratch;
        if batch == 0 {
            return Ok(());
        }

        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_real = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = if need_scratch > 0 {
            Some(scratch.ok_or_else(|| MetalError::InvalidArgument {
                message: "MetalRfftPlan3D requires a scratch SharedMetalBuffer".into(),
            })?)
        } else {
            None
        };

        let trans_bytes = if self.needs_transpose() {
            checked_align_up(need_spec, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };
        let inner_off = scratch_offset
            .checked_add(trans_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_buf = if need_scratch > trans_bytes {
            scratch_ref
        } else {
            None
        };

        let trans_pipe = S::pipe_transpose_2d(self.kernels);

        // 3-cyclic-transpose zero-extra-copy path when all three spectral dimensions > 1:
        // rfft_d2 (`real -> scratch`), T1 (`scratch -> spec`), fft_d1 (`spec`),
        // T2 (`spec -> scratch`), fft_d0 (`scratch`), T3 (`scratch -> spec`).
        if self.d0 > 1 && self.d1 > 1 && spec_d2 > 1 {
            let scratch_buf = scratch_ref.expect("validated transpose scratch");

            self.rfft_d2.encode_forward_at(
                (real_work, real_offset),
                (scratch_buf, scratch_offset),
                (inner_buf, inner_off),
                batch * self.d0 * self.d1,
                rec,
            )?;

            encode_transpose(
                trans_pipe,
                scratch_buf,
                scratch_offset,
                spectrum,
                spec_offset,
                self.d0 * self.d1,
                spec_d2,
                batch,
                rec,
            )?;

            self.plan_d1.encode_passes(
                spectrum,
                spec_offset,
                inner_buf,
                inner_off,
                batch * spec_d2 * self.d0,
                false,
                S::ONE_SCALE,
                rec,
            )?;

            encode_transpose(
                trans_pipe,
                spectrum,
                spec_offset,
                scratch_buf,
                scratch_offset,
                spec_d2 * self.d0,
                self.d1,
                batch,
                rec,
            )?;

            self.plan_d0.encode_passes(
                scratch_buf,
                scratch_offset,
                inner_buf,
                inner_off,
                batch * self.d1 * spec_d2,
                false,
                S::ONE_SCALE,
                rec,
            )?;

            encode_transpose(
                trans_pipe,
                scratch_buf,
                scratch_offset,
                spectrum,
                spec_offset,
                self.d1 * spec_d2,
                self.d0,
                batch,
                rec,
            )?;

            return Ok(());
        }

        // 1. Axis 2: real-to-complex FFT along contiguous rows
        self.rfft_d2.encode_forward_at(
            (real_work, real_offset),
            (spectrum, spec_offset),
            (inner_buf, inner_off),
            batch * self.d0 * self.d1,
            rec,
        )?;

        // 2. Axis 1: complex FFT along `d1`
        if self.d1 > 1 {
            if spec_d2 > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum,
                    spec_offset,
                    scratch_buf,
                    scratch_offset,
                    self.d1,
                    spec_d2,
                    batch * self.d0,
                    rec,
                )?;

                self.plan_d1.encode_passes(
                    scratch_buf,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    batch * self.d0 * spec_d2,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    scratch_offset,
                    spectrum,
                    spec_offset,
                    spec_d2,
                    self.d1,
                    batch * self.d0,
                    rec,
                )?;
            } else {
                self.plan_d1.encode_passes(
                    spectrum,
                    spec_offset,
                    inner_buf,
                    inner_off,
                    batch * self.d0,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;
            }
        }

        // 3. Axis 0: complex FFT along `d0`
        if self.d0 > 1 {
            let spec_plane = self.d1 * spec_d2;

            if spec_plane > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum,
                    spec_offset,
                    scratch_buf,
                    scratch_offset,
                    self.d0,
                    spec_plane,
                    batch,
                    rec,
                )?;

                self.plan_d0.encode_passes(
                    scratch_buf,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    batch * spec_plane,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    scratch_offset,
                    spectrum,
                    spec_offset,
                    spec_plane,
                    self.d0,
                    batch,
                    rec,
                )?;
            } else {
                self.plan_d0.encode_passes(
                    spectrum,
                    spec_offset,
                    inner_buf,
                    inner_off,
                    batch,
                    false,
                    S::ONE_SCALE,
                    rec,
                )?;
            }
        }

        Ok(())
    }

    /// Encode batched inverse 3D RFFT passes with explicit byte offsets on all buffers.
    pub(crate) fn encode_inverse_at<'b>(
        &'b self,
        spectrum_work: (GraphBuffer<'b>, usize),
        real_out: (GraphBuffer<'b>, usize),
        scratch: (Option<GraphBuffer<'b>>, usize),
        batch: usize,
        scale: [f32; 2],
        rec: &mut PassRecorder<'b>,
    ) -> Result<(), MetalFftError> {
        let (spectrum_work, spec_offset) = spectrum_work;
        let (real_out, real_offset) = real_out;
        let (scratch, scratch_offset) = scratch;
        if batch == 0 {
            return Ok(());
        }

        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_real = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;
        let _ = to_u32(total_real)?;
        let _ = to_u32(total_spec)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = if need_scratch > 0 {
            Some(scratch.ok_or_else(|| MetalError::InvalidArgument {
                message: "MetalRfftPlan3D requires a scratch SharedMetalBuffer".into(),
            })?)
        } else {
            None
        };

        let trans_bytes = if self.needs_transpose() {
            checked_align_up(need_spec, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?
        } else {
            0
        };
        let inner_off = scratch_offset
            .checked_add(trans_bytes)
            .ok_or(FftError::SizeOverflow)?;
        let inner_buf = if need_scratch > trans_bytes {
            scratch_ref
        } else {
            None
        };

        let trans_pipe = S::pipe_transpose_2d(self.kernels);

        // 3-cyclic-transpose zero-extra-copy path when all three spectral dimensions > 1:
        // T1 (`spec -> scratch`: (d0, d1*sz) -> (d1, sz, d0)), ifft_d0 (`scratch`),
        // T2 (`scratch -> spec`: (d1, sz*d0) -> (sz, d0, d1)), ifft_d1 (`spec`),
        // T3 (`spec -> scratch`: (sz, d0*d1) -> (d0, d1, sz)), irfft_d2 (`scratch -> real`).
        if self.d0 > 1 && self.d1 > 1 && spec_d2 > 1 {
            let scratch_buf = scratch_ref.expect("validated transpose scratch");

            encode_transpose(
                trans_pipe,
                spectrum_work,
                spec_offset,
                scratch_buf,
                scratch_offset,
                self.d0,
                self.d1 * spec_d2,
                batch,
                rec,
            )?;

            self.plan_d0.encode_passes(
                scratch_buf,
                scratch_offset,
                inner_buf,
                inner_off,
                batch * self.d1 * spec_d2,
                true,
                S::ONE_SCALE,
                rec,
            )?;

            encode_transpose(
                trans_pipe,
                scratch_buf,
                scratch_offset,
                spectrum_work,
                spec_offset,
                self.d1,
                spec_d2 * self.d0,
                batch,
                rec,
            )?;

            self.plan_d1.encode_passes(
                spectrum_work,
                spec_offset,
                inner_buf,
                inner_off,
                batch * spec_d2 * self.d0,
                true,
                S::ONE_SCALE,
                rec,
            )?;

            encode_transpose(
                trans_pipe,
                spectrum_work,
                spec_offset,
                scratch_buf,
                scratch_offset,
                spec_d2,
                self.d0 * self.d1,
                batch,
                rec,
            )?;

            self.rfft_d2.encode_inverse_at(
                (scratch_buf, scratch_offset),
                (real_out, real_offset),
                (inner_buf, inner_off),
                batch * self.d0 * self.d1,
                scale,
                rec,
            )?;

            return Ok(());
        }

        // 1. Axis 0 inverse complex FFT
        if self.d0 > 1 {
            let spec_plane = self.d1 * spec_d2;

            if spec_plane > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum_work,
                    spec_offset,
                    scratch_buf,
                    scratch_offset,
                    self.d0,
                    spec_plane,
                    batch,
                    rec,
                )?;

                self.plan_d0.encode_passes(
                    scratch_buf,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    batch * spec_plane,
                    true,
                    S::ONE_SCALE,
                    rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    scratch_offset,
                    spectrum_work,
                    spec_offset,
                    spec_plane,
                    self.d0,
                    batch,
                    rec,
                )?;
            } else {
                self.plan_d0.encode_passes(
                    spectrum_work,
                    spec_offset,
                    inner_buf,
                    inner_off,
                    batch,
                    true,
                    S::ONE_SCALE,
                    rec,
                )?;
            }
        }

        // 2. Axis 1 inverse complex FFT
        if self.d1 > 1 {
            if spec_d2 > 1 {
                let scratch_buf = scratch_ref.expect("validated transpose scratch");

                encode_transpose(
                    trans_pipe,
                    spectrum_work,
                    spec_offset,
                    scratch_buf,
                    scratch_offset,
                    self.d1,
                    spec_d2,
                    batch * self.d0,
                    rec,
                )?;

                self.plan_d1.encode_passes(
                    scratch_buf,
                    scratch_offset,
                    inner_buf,
                    inner_off,
                    batch * self.d0 * spec_d2,
                    true,
                    S::ONE_SCALE,
                    rec,
                )?;

                encode_transpose(
                    trans_pipe,
                    scratch_buf,
                    scratch_offset,
                    spectrum_work,
                    spec_offset,
                    spec_d2,
                    self.d1,
                    batch * self.d0,
                    rec,
                )?;
            } else {
                self.plan_d1.encode_passes(
                    spectrum_work,
                    spec_offset,
                    inner_buf,
                    inner_off,
                    batch * self.d0,
                    true,
                    S::ONE_SCALE,
                    rec,
                )?;
            }
        }

        // 3. Axis 2 inverse complex-to-real FFT with fused normalization
        self.rfft_d2.encode_inverse_at(
            (spectrum_work, spec_offset),
            (real_out, real_offset),
            (inner_buf, inner_off),
            batch * self.d0 * self.d1,
            scale,
            rec,
        )?;

        Ok(())
    }

    /// Record a batched forward 3D GPU RFFT into `graph` for deferred single-command-buffer
    /// execution.
    ///
    /// For non-SRAM even `d2`, `real_work` is overwritten in place during axis-2 RFFTs.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers alias, are too small, belong to a different graph,
    /// or required scratch is missing.
    pub fn encode_forward_shared<'b>(
        &'b self,
        real_work: impl Into<GraphBuffer<'b>>,
        spectrum: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let real_buf = real_work.into();
        let spec_buf = spectrum.into();

        if real_buf.same_backing(spec_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalRfftPlan3D real_work and spectrum buffers must be distinct".into(),
            }
            .into());
        }

        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_real = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;

        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if real_buf.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D real input".into(),
            }
            .into());
        }

        if spec_buf.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D spectrum output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[real_buf, spec_buf],
            "MetalRfftPlan3D",
        )?;

        self.encode_forward_at(
            (real_buf, 0),
            (spec_buf, 0),
            (scratch_ref, 0),
            batch,
            graph.recorder_mut(),
        )
    }

    /// Record a batched inverse 3D GPU complex-to-real FFT into `graph` for deferred
    /// single-command-buffer execution.
    ///
    /// `spectrum_work` is overwritten in place during axis-0 and axis-1 transforms.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on element-count or byte-size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if `batch` or total element counts exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if buffers alias, are too small, belong to a different graph,
    /// or required scratch is missing.
    pub fn encode_inverse_shared<'b>(
        &'b self,
        spectrum_work: impl Into<GraphBuffer<'b>>,
        real_out: impl Into<GraphBuffer<'b>>,
        scratch: impl Into<GraphScratch<'b>>,
        batch: usize,
        normalization: Normalization,
        graph: &mut MetalFftGraph<'b>,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let spec_buf = spectrum_work.into();
        let real_buf = real_out.into();

        if spec_buf.same_backing(real_buf) {
            return Err(MetalError::InvalidArgument {
                message: "MetalRfftPlan3D spectrum_work and real_out buffers must be distinct"
                    .into(),
            }
            .into());
        }

        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_d2 = self.rfft_d2.spectrum_len();
        let spec_vol = self.d0 * self.d1 * spec_d2;
        let total_real = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;
        let total_spec = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;

        let need_spec = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;

        if spec_buf.logical_bytes() < need_spec {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D spectrum input".into(),
            }
            .into());
        }

        if real_buf.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalRfftPlan3D real output".into(),
            }
            .into());
        }

        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_ref = graph.resolve_scratch(
            scratch.into(),
            need_scratch,
            &[spec_buf, real_buf],
            "MetalRfftPlan3D",
        )?;

        let scale = normalization
            .scale_factor(Direction::Inverse, real_vol)
            .map(S::scale_from_f64)
            .unwrap_or(S::ONE_SCALE);

        self.encode_inverse_at(
            (spec_buf, 0),
            (real_buf, 0),
            (scratch_ref, 0),
            batch,
            scale,
            graph.recorder_mut(),
        )
    }

    /// Execute batched forward 3D GPU RFFT directly on Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn forward_shared(
        &self,
        real_work: &mut SharedMetalBuffer,
        spectrum: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_forward_shared(real_work, spectrum, scratch.as_deref(), batch, &mut graph)?;

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { graph.execute() }
    }

    /// Execute batched inverse 3D GPU complex-to-real FFT directly on Unified-Memory buffers.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] on size overflow, [`MetalFftError::ExceedsGpuLimit`] if
    /// `batch` or total element counts exceed `u32::MAX`, or [`MetalFftError::Metal`] if buffers
    /// are too small, required scratch is missing, or Metal command-buffer execution fails.
    pub fn inverse_shared(
        &self,
        spectrum_work: &mut SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: Option<&mut SharedMetalBuffer>,
        batch: usize,
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut graph = MetalFftGraph::with_context(self.ctx);
        self.encode_inverse_shared(
            spectrum_work,
            real_out,
            scratch.as_deref(),
            batch,
            normalization,
            &mut graph,
        )?;

        // SAFETY: Buffers are exclusively borrowed and bounds-checked above.
        unsafe { graph.execute() }
    }

    /// Batched forward 3D GPU RFFT reusing pooled Unified-Memory buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len()` is not a multiple of `d0 * d1 * d2`,
    /// `output.len()` does not match `batch * d0 * d1 * (d2 / 2 + 1)`, or size calculations
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_batch_with(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if !input.len().is_multiple_of(real_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: real_vol,
                actual: input.len(),
            }
            .into());
        }

        let batch = input.len() / real_vol;
        let expected_out = batch.checked_mul(spec_vol).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let real_bytes = input
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = output
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (real_buf, spec_buf, scratch) =
            workspace.acquire_io_and_scratch(real_bytes, spec_bytes, sb)?;

        S::upload_real(input, real_buf);
        self.forward_shared(real_buf, spec_buf, scratch, batch)?;
        S::download_complex(spec_buf, output);

        Ok(())
    }

    /// Batched inverse 3D GPU complex-to-real FFT reusing pooled buffers in `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectra.len()` is not a multiple of
    /// `d0 * d1 * (d2 / 2 + 1)`, `output.len()` does not match `batch * d0 * d1 * d2`, or size
    /// calculations overflow, [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_batch_with(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if !spectra.len().is_multiple_of(spec_vol) {
            return Err(FftError::BatchLengthMismatch {
                stride: spec_vol,
                actual: spectra.len(),
            }
            .into());
        }

        let batch = spectra.len() / spec_vol;
        let expected_out = batch.checked_mul(real_vol).ok_or(FftError::SizeOverflow)?;

        if output.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: output.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let spec_bytes = spectra
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = output
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;
        let (spec_buf, real_buf, scratch) =
            workspace.acquire_io_and_scratch(spec_bytes, real_bytes, sb)?;

        S::upload_complex(spectra, spec_buf);
        self.inverse_shared(spec_buf, real_buf, scratch, batch, normalization)?;
        S::download_real(real_buf, output);

        Ok(())
    }

    /// Batched forward 3D GPU RFFT (`input.len() == batch * d0 * d1 * d2`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward_batch(
        &self,
        input: &[S],
        output: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.forward_batch_with(input, output, &mut ws)
    }

    /// Batched inverse 3D GPU complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectra` or `output` lengths are mismatched or overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if batch dimensions exceed `u32::MAX`, or
    /// [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_batch(
        &self,
        spectra: &[Complex<S>],
        output: &mut [S],
        normalization: Normalization,
    ) -> Result<(), MetalFftError> {
        let mut ws = MetalWorkspace::with_context(self.ctx);
        self.inverse_batch_with(spectra, output, normalization, &mut ws)
    }

    /// Forward 3D GPU real-to-complex FFT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `input.len() != d0 * d1 * d2` or on size overflow,
    /// [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed `u32::MAX`,
    /// or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn forward(&self, input: &[S]) -> Result<Vec<Complex<S>>, MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if input.len() != real_vol {
            return Err(FftError::LengthMismatch {
                expected: real_vol,
                actual: input.len(),
            }
            .into());
        }

        let mut out = vec![Complex::new(S::ZERO, S::ZERO); spec_vol];
        self.forward_batch(input, &mut out)?;
        Ok(out)
    }

    /// Unnormalized inverse 3D GPU complex-to-real FFT returning a newly allocated `Vec`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectrum.len() != d0 * d1 * (d2 / 2 + 1)` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if spectrum.len() != spec_vol {
            return Err(FftError::LengthMismatch {
                expected: spec_vol,
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; real_vol];
        self.inverse_batch(spectrum, &mut out, Normalization::Unnormalized)?;
        Ok(out)
    }

    /// Normalized (`1 / (d0 * d1 * d2)`) inverse 3D GPU complex-to-real FFT.
    ///
    /// # Errors
    ///
    /// Returns [`MetalFftError::Fft`] if `spectrum.len() != d0 * d1 * (d2 / 2 + 1)` or on size
    /// overflow, [`MetalFftError::ExceedsGpuLimit`] if internal transform dimensions exceed
    /// `u32::MAX`, or [`MetalFftError::Metal`] if GPU buffer allocation or execution fails.
    pub fn inverse_normalized(&self, spectrum: &[Complex<S>]) -> Result<Vec<S>, MetalFftError> {
        let real_vol = self.d0 * self.d1 * self.d2;
        let spec_vol = self.d0 * self.d1 * self.rfft_d2.spectrum_len();

        if spectrum.len() != spec_vol {
            return Err(FftError::LengthMismatch {
                expected: spec_vol,
                actual: spectrum.len(),
            }
            .into());
        }

        let mut out = vec![S::ZERO; real_vol];
        self.inverse_batch(spectrum, &mut out, Normalization::Normalized)?;
        Ok(out)
    }
}
