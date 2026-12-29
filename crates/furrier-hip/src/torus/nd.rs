//! Arbitrary-dimension AMD HIP GPU quasi-periodic torus FFT plan (`HipTorusPlanNd`).

use super::*;

enum TorusNdBackend<S: HipScalar> {
    D1(HipRfftPlan<S>),
    D2(HipRfftPlan2D<S>),
    D3(HipRfftPlan3D<S>),
    General {
        last_rfft: HipRfftPlan<S>,
        outer_plans: Vec<HipFftPlan<S>>,
    },
}

/// Arbitrary-dimension (`D >= 1` tones) AMD HIP GPU real quasi-periodic torus Fourier transform
/// plan matching [`furrier_spectral::RealTorusPlanNd`], with GPU tone scatter/gather,
/// VRAM-resident execution, and `HipGraph` capture.
pub struct HipTorusPlanNd<S: HipScalar> {
    num_dims: usize,
    base_freqs_hz: Vec<f64>,
    tones_flat: Vec<i32>,
    freqs_hz: Vec<f64>,
    omegas: Vec<f64>,
    dev_tone_map: HipBuffer,
    dev_dense_scatter_map: HipBuffer,
    grid_shape: Vec<usize>,
    s_total: usize,
    spec_buf_len: usize,
    backend: TorusNdBackend<S>,
    graph_cache: PlanGraphCache,
}

impl<S: HipScalar> fmt::Debug for HipTorusPlanNd<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HipTorusPlanNd")
            .field("scalar", &S::LABEL)
            .field("num_dims", &self.num_dims)
            .field("num_tones", &self.freqs_hz.len())
            .field("grid_shape", &self.grid_shape)
            .finish()
    }
}

#[derive(Clone, Copy)]
struct ToneEnumCfg<'a> {
    freqs_hz: &'a [f64],
    harmonics: &'a [i32],
    truncation: TorusTruncation,
    eps: f64,
}

fn enumerate_nd_tones(
    dim: usize,
    cfg: ToneEnumCfg<'_>,
    diamond_acc: f64,
    current: &mut Vec<i32>,
    out: &mut Vec<(f64, Vec<i32>)>,
) {
    let ToneEnumCfg {
        freqs_hz,
        harmonics,
        truncation,
        eps,
    } = cfg;
    let d_total = freqs_hz.len();
    if dim == d_total {
        if current.iter().all(|&k| k == 0) {
            return;
        }
        let f: f64 = current
            .iter()
            .zip(freqs_hz.iter())
            .map(|(&k, &f_i)| (k as f64) * f_i)
            .sum();
        let keep = if f > eps {
            true
        } else if f < -eps {
            false
        } else {
            current.iter().find(|&&k| k != 0).is_some_and(|&k| k > 0)
        };
        if keep {
            out.push((f.max(0.0), current.clone()));
        }
        return;
    }
    let h = harmonics[dim];
    let inv_h = 1.0 / (h as f64);
    for k in -h..=h {
        let next_acc = diamond_acc + (k.abs() as f64) * inv_h;
        if truncation == TorusTruncation::Diamond && next_acc > 1.0 + 1e-12 {
            continue;
        }
        current.push(k);
        enumerate_nd_tones(dim + 1, cfg, next_acc, current, out);
        current.pop();
    }
}

impl<S: HipScalar> HipTorusPlanNd<S> {
    /// Construct a GPU N-D real torus plan from `config` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on invalid config, or [`HipFftError::Hip`].
    pub fn new(config: TorusConfigNd) -> Result<Self, HipFftError> {
        Self::with_precision(config, HipFftPrecision::Auto)
    }

    /// Construct a GPU N-D real torus plan with an explicit [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_precision(
        config: TorusConfigNd,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, config, precision)
    }

    /// Construct a GPU N-D real torus plan bound to `ctx` and `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`], [`HipFftError::Fft`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        config: TorusConfigNd,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        let num_dims = config.freqs_hz.len();
        if num_dims == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "TorusConfigNd requires at least 1 fundamental frequency".into(),
            }
            .into());
        }
        if config.harmonics.len() != num_dims {
            return Err(SpectralError::LengthMismatch {
                expected: num_dims,
                actual: config.harmonics.len(),
            }
            .into());
        }
        if config.oversample == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "oversample must be at least 1".into(),
            }
            .into());
        }

        let mut harms_i32 = Vec::with_capacity(num_dims);
        let mut f_scale = 0.0_f64;
        for (&f_hz, &h) in config.freqs_hz.iter().zip(config.harmonics.iter()) {
            if !f_hz.is_finite() || f_hz <= 0.0 {
                return Err(SpectralError::InvalidParameter {
                    message: "all torus fundamental frequencies must be positive and finite".into(),
                }
                .into());
            }
            if h == 0 {
                return Err(SpectralError::InvalidParameter {
                    message: "all torus harmonic orders must be at least 1".into(),
                }
                .into());
            }
            let hi = i32::try_from(h).map_err(|_| SpectralError::InvalidParameter {
                message: "harmonic order exceeds i32 range".into(),
            })?;
            harms_i32.push(hi);
            f_scale = f_scale.max(f_hz);
        }

        let mut raw_tones = Vec::new();
        let mut scratch_k = Vec::with_capacity(num_dims);
        enumerate_nd_tones(
            0,
            ToneEnumCfg {
                freqs_hz: &config.freqs_hz,
                harmonics: &harms_i32,
                truncation: config.truncation,
                eps: 1e-12 * f_scale,
            },
            0.0,
            &mut scratch_k,
            &mut raw_tones,
        );
        raw_tones.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let num_tones = 1 + raw_tones.len();
        let mut tones_flat = Vec::with_capacity(num_tones * num_dims);
        let mut freqs_hz = Vec::with_capacity(num_tones);
        let mut omegas = Vec::with_capacity(num_tones);
        tones_flat.resize(num_dims, 0);
        freqs_hz.push(0.0);
        omegas.push(0.0);
        for (f, kvec) in &raw_tones {
            tones_flat.extend_from_slice(kvec);
            freqs_hz.push(*f);
            omegas.push(std::f64::consts::TAU * *f);
        }

        let mut grid_shape = Vec::with_capacity(num_dims);
        let mut s_total = 1usize;
        for &h in &config.harmonics {
            let min_s = config
                .oversample
                .checked_mul(2 * h + 1)
                .ok_or(FftError::SizeOverflow)?
                .max(4);
            let s = next_fast_len(min_s);
            s_total = s_total.checked_mul(s).ok_or(FftError::SizeOverflow)?;
            grid_shape.push(s);
        }

        let sc = grid_shape[num_dims - 1] / 2 + 1;
        let outer_prod: usize = grid_shape[..num_dims - 1].iter().product();
        let spec_buf_len = outer_prod.checked_mul(sc).ok_or(FftError::SizeOverflow)?;

        let mut mappings = Vec::with_capacity(num_tones);
        mappings.push(ToneMapping::Direct(0));
        for t in 1..num_tones {
            let kvec = &tones_flat[t * num_dims..(t + 1) * num_dims];
            let mut pos_row = 0usize;
            let mut conj_row = 0usize;
            for d in 0..(num_dims - 1) {
                let sd = grid_shape[d];
                let md = kvec[d].rem_euclid(sd as i32) as usize;
                let cd = (-kvec[d]).rem_euclid(sd as i32) as usize;
                pos_row = pos_row * sd + md;
                conj_row = conj_row * sd + cd;
            }
            let k_last = kvec[num_dims - 1];
            if k_last == 0 {
                mappings.push(ToneMapping::DcCol {
                    pos_idx: pos_row * sc,
                    conj_idx: conj_row * sc,
                });
            } else if k_last > 0 {
                mappings.push(ToneMapping::Direct(pos_row * sc + (k_last as usize)));
            } else {
                mappings.push(ToneMapping::Conjugated(
                    conj_row * sc + ((-k_last) as usize),
                ));
            }
        }
        let dev_tone_map = upload_tone_map(ctx, &mappings)?;
        let dev_dense_scatter_map = upload_dense_scatter_map(ctx, spec_buf_len, &mappings)?;

        let backend = match num_dims {
            1 => TorusNdBackend::D1(HipRfftPlan::<S>::with_context_and_precision(
                ctx,
                grid_shape[0],
                precision,
            )?),
            2 => TorusNdBackend::D2(HipRfftPlan2D::<S>::with_context_and_precision(
                ctx,
                grid_shape[0],
                grid_shape[1],
                precision,
            )?),
            3 => TorusNdBackend::D3(HipRfftPlan3D::<S>::with_context_and_precision(
                ctx,
                grid_shape[0],
                grid_shape[1],
                grid_shape[2],
                precision,
            )?),
            _ => {
                let last_rfft = HipRfftPlan::<S>::with_context_and_precision(
                    ctx,
                    grid_shape[num_dims - 1],
                    precision,
                )?;
                let mut outer_plans = Vec::with_capacity(num_dims - 1);
                for &s in &grid_shape[..num_dims - 1] {
                    outer_plans.push(HipFftPlan::<S>::with_context_and_precision(
                        ctx, s, precision,
                    )?);
                }
                TorusNdBackend::General {
                    last_rfft,
                    outer_plans,
                }
            }
        };

        Ok(Self {
            num_dims,
            base_freqs_hz: config.freqs_hz,
            tones_flat,
            freqs_hz,
            omegas,
            dev_tone_map,
            dev_dense_scatter_map,
            grid_shape,
            s_total,
            spec_buf_len,
            backend,
            graph_cache: PlanGraphCache::new(),
        })
    }

    /// Number of fundamental tones (dimensions `D`).
    #[must_use]
    #[inline]
    pub fn num_dims(&self) -> usize {
        self.num_dims
    }

    /// Number of canonical nonnegative tones including DC.
    #[must_use]
    #[inline]
    pub fn num_tones(&self) -> usize {
        self.freqs_hz.len()
    }

    /// Borrow the integer harmonic index vector `[k_0, ..., k_{D-1}]` for tone `index`.
    #[must_use]
    #[inline]
    pub fn tone_indices(&self, index: usize) -> &[i32] {
        &self.tones_flat[index * self.num_dims..(index + 1) * self.num_dims]
    }

    /// Physical frequencies `sum_d k_d * f_d >= 0` in Hz.
    #[must_use]
    #[inline]
    pub fn freqs_hz(&self) -> &[f64] {
        &self.freqs_hz
    }

    /// Angular frequencies `2 * pi * freqs_hz` in rad/s.
    #[must_use]
    #[inline]
    pub fn omegas(&self) -> &[f64] {
        &self.omegas
    }

    /// Update the primary fundamental frequency `f1_hz` in place, rescaling `freqs_hz` and
    /// `omegas` without reallocating HIP FFT plans or VRAM buffers.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] if `f1_hz` is not positive and finite.
    pub fn update_f1(&mut self, f1_hz: f64) -> Result<(), HipFftError> {
        if !f1_hz.is_finite() || f1_hz <= 0.0 {
            return Err(FftError::InvalidParameter {
                message: "f1_hz must be positive and finite".into(),
            }
            .into());
        }

        self.base_freqs_hz[0] = f1_hz;
        let d = self.num_dims;
        for t in 0..self.freqs_hz.len() {
            let kvec = &self.tones_flat[t * d..(t + 1) * d];
            let f: f64 = kvec
                .iter()
                .zip(self.base_freqs_hz.iter())
                .map(|(&k, &fb)| (k as f64) * fb)
                .sum::<f64>()
                .max(0.0);
            self.freqs_hz[t] = f;
            self.omegas[t] = std::f64::consts::TAU * f;
        }

        Ok(())
    }

    /// Time/torus collocation grid dimensions `[s_0, ..., s_{D-1}]`.
    #[must_use]
    #[inline]
    pub fn grid_shape(&self) -> &[usize] {
        &self.grid_shape
    }

    /// Total time/torus sample count `prod(grid_shape)`.
    #[must_use]
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.s_total
    }

    /// Borrow the underlying [`HipContext`].
    #[must_use]
    #[inline]
    pub fn context(&self) -> &'static HipContext {
        match &self.backend {
            TorusNdBackend::D1(p) => p.context(),
            TorusNdBackend::D2(p) => p.context(),
            TorusNdBackend::D3(p) => p.context(),
            TorusNdBackend::General { last_rfft, .. } => last_rfft.context(),
        }
    }

    #[inline]
    fn gpu_precision(&self) -> GpuPrecision {
        match &self.backend {
            TorusNdBackend::D1(p) => p.gpu_precision(),
            TorusNdBackend::D2(p) => p.gpu_precision(),
            TorusNdBackend::D3(p) => p.gpu_precision(),
            TorusNdBackend::General { last_rfft, .. } => last_rfft.gpu_precision(),
        }
    }

    #[inline]
    fn kernels(&self) -> &'static PrecisionKernels {
        match &self.backend {
            TorusNdBackend::D1(p) => p.kernels(),
            TorusNdBackend::D2(p) => p.kernels(),
            TorusNdBackend::D3(p) => p.kernels(),
            TorusNdBackend::General { last_rfft, .. } => last_rfft.kernels(),
        }
    }

    fn checked_scratch_layout(&self, batch: usize) -> Result<(usize, usize, usize), HipFftError> {
        if batch == 0 {
            return Ok((0, 0, 0));
        }
        let cbytes = self.gpu_precision().complex_bytes();
        let half_raw = batch
            .checked_mul(self.spec_buf_len)
            .and_then(|v| v.checked_mul(cbytes))
            .ok_or(FftError::SizeOverflow)?;
        let half_span =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let inner = match &self.backend {
            TorusNdBackend::D1(p) => p.checked_scratch_bytes(batch)?,
            TorusNdBackend::D2(p) => p.checked_scratch_bytes(batch, true)?,
            TorusNdBackend::D3(p) => p.checked_scratch_bytes(batch, true)?,
            TorusNdBackend::General {
                last_rfft,
                outer_plans,
            } => {
                let outer_prod: usize = self.grid_shape[..self.num_dims - 1].iter().product();
                let total_spec = batch
                    .checked_mul(self.spec_buf_len)
                    .ok_or(FftError::SizeOverflow)?;
                let mut max_inner = last_rfft.checked_scratch_bytes(batch * outer_prod)?;
                for (d, plan) in outer_plans.iter().enumerate() {
                    let b_axis = total_spec / self.grid_shape[d];
                    max_inner = max_inner.max(plan.checked_scratch_bytes(b_axis)?);
                }
                half_span
                    .checked_add(max_inner)
                    .ok_or(FftError::SizeOverflow)?
            }
        };
        let total = half_span.checked_add(inner).ok_or(FftError::SizeOverflow)?;
        Ok((half_span, inner, total))
    }

    /// Required VRAM scratch buffer size in bytes for VRAM-resident batched N-D torus transforms.
    #[must_use]
    pub fn scratch_bytes(&self, batch: usize) -> usize {
        self.checked_scratch_layout(batch)
            .map_or(usize::MAX, |(_, _, total)| total)
    }

    unsafe fn encode_ifft_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: TorusIo<'_>,
        batch: usize,
    ) -> Result<(), HipFftError> {
        let TorusIo {
            dev_spec,
            spec_offset,
            dev_samples,
            samples_offset,
            scratch,
            scratch_offset,
        } = io;
        if batch == 0 {
            return Ok(());
        }
        let (half_span, inner_bytes, _) = self.checked_scratch_layout(batch)?;
        let inner_off = scratch_offset
            .checked_add(half_span)
            .ok_or(FftError::SizeOverflow)?;
        let kernels = self.kernels();
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let map_params = TorusMapParams {
            num_tones: to_u32(self.num_tones())?,
            spec_buf_len: to_u32(self.spec_buf_len)?,
            batch: to_u32(batch)?,
            _pad: 0,
            scale_hi: 1.0,
            scale_lo: 0.0,
            scale_f64: 1.0,
        };

        // SAFETY: `scratch[scratch_offset..inner_off]` holds the half-spectrum; `inner_off..` holds inner scratch.
        unsafe {
            target.launch_1d(
                &kernels.torus_scatter_dense,
                &[
                    (dev_spec, spec_offset),
                    (&self.dev_dense_scatter_map, 0),
                    (scratch, scratch_offset),
                ],
                &map_params,
                total_spec,
            )?;
            match &self.backend {
                TorusNdBackend::D1(p) => {
                    let inner_scr = (inner_bytes > 0).then_some(scratch);
                    p.encode_inverse_scaled_target(
                        target,
                        scratch,
                        scratch_offset,
                        dev_samples,
                        samples_offset,
                        inner_scr,
                        inner_off,
                        batch,
                        1.0,
                    )?;
                }
                TorusNdBackend::D2(p) => {
                    p.encode_inverse_scaled_target(
                        target,
                        scratch,
                        scratch_offset,
                        dev_samples,
                        samples_offset,
                        scratch,
                        inner_off,
                        batch,
                        1.0,
                    )?;
                }
                TorusNdBackend::D3(p) => {
                    p.encode_inverse_scaled_target(
                        target,
                        scratch,
                        scratch_offset,
                        dev_samples,
                        samples_offset,
                        scratch,
                        inner_off,
                        batch,
                        1.0,
                    )?;
                }
                TorusNdBackend::General {
                    last_rfft,
                    outer_plans,
                } => {
                    let sc = last_rfft.spectrum_len();
                    let outer_prod: usize = self.grid_shape[..self.num_dims - 1].iter().product();
                    let trans_off = inner_off;
                    let fft_inner_off = trans_off
                        .checked_add(half_span)
                        .ok_or(FftError::SizeOverflow)?;
                    let mut tail = sc;
                    let mut lead = outer_prod;
                    for d in (0..self.num_dims - 1).rev() {
                        let sd = self.grid_shape[d];
                        lead /= sd;
                        let b_lead = batch * lead;
                        let b_fft = b_lead * tail;
                        encode_transpose_target(
                            target,
                            kernels,
                            scratch,
                            scratch_offset,
                            scratch,
                            trans_off,
                            sd,
                            tail,
                            b_lead,
                        )?;
                        outer_plans[d].encode_passes_target(
                            target,
                            scratch,
                            trans_off,
                            Some(scratch),
                            fft_inner_off,
                            b_fft,
                            true,
                            1.0,
                        )?;
                        encode_transpose_target(
                            target,
                            kernels,
                            scratch,
                            trans_off,
                            scratch,
                            scratch_offset,
                            tail,
                            sd,
                            b_lead,
                        )?;
                        tail *= sd;
                    }
                    last_rfft.encode_inverse_scaled_target(
                        target,
                        scratch,
                        scratch_offset,
                        dev_samples,
                        samples_offset,
                        Some(scratch),
                        fft_inner_off,
                        batch * outer_prod,
                        1.0,
                    )?;
                }
            }
        }
        Ok(())
    }

    unsafe fn encode_fft_target(
        &self,
        target: &mut DispatchTarget<'_>,
        io: TorusIo<'_>,
        batch: usize,
    ) -> Result<(), HipFftError> {
        let TorusIo {
            dev_spec,
            spec_offset,
            dev_samples,
            samples_offset,
            scratch,
            scratch_offset,
        } = io;
        if batch == 0 {
            return Ok(());
        }
        let (half_span, inner_bytes, _) = self.checked_scratch_layout(batch)?;
        let inner_off = scratch_offset
            .checked_add(half_span)
            .ok_or(FftError::SizeOverflow)?;
        let kernels = self.kernels();
        let total_tones = batch
            .checked_mul(self.num_tones())
            .ok_or(FftError::SizeOverflow)?;
        let inv_s = 1.0 / (self.s_total as f64);
        let (scale_hi, scale_lo, scale_f64) = S::scale_components(inv_s);
        let map_params = TorusMapParams {
            num_tones: to_u32(self.num_tones())?,
            spec_buf_len: to_u32(self.spec_buf_len)?,
            batch: to_u32(batch)?,
            _pad: 0,
            scale_hi,
            scale_lo,
            scale_f64,
        };

        // SAFETY: `scratch[scratch_offset..inner_off]` holds the half-spectrum; `inner_off..` holds inner scratch.
        unsafe {
            match &self.backend {
                TorusNdBackend::D1(p) => {
                    let inner_scr = (inner_bytes > 0).then_some(scratch);
                    p.encode_forward_target(
                        target,
                        dev_samples,
                        samples_offset,
                        scratch,
                        scratch_offset,
                        inner_scr,
                        inner_off,
                        batch,
                    )?;
                }
                TorusNdBackend::D2(p) => {
                    p.encode_forward_target(
                        target,
                        dev_samples,
                        samples_offset,
                        scratch,
                        scratch_offset,
                        scratch,
                        inner_off,
                        batch,
                    )?;
                }
                TorusNdBackend::D3(p) => {
                    p.encode_forward_target(
                        target,
                        dev_samples,
                        samples_offset,
                        scratch,
                        scratch_offset,
                        scratch,
                        inner_off,
                        batch,
                    )?;
                }
                TorusNdBackend::General {
                    last_rfft,
                    outer_plans,
                } => {
                    let sc = last_rfft.spectrum_len();
                    let outer_prod: usize = self.grid_shape[..self.num_dims - 1].iter().product();
                    let trans_off = inner_off;
                    let fft_inner_off = trans_off
                        .checked_add(half_span)
                        .ok_or(FftError::SizeOverflow)?;
                    last_rfft.encode_forward_target(
                        target,
                        dev_samples,
                        samples_offset,
                        scratch,
                        scratch_offset,
                        Some(scratch),
                        fft_inner_off,
                        batch * outer_prod,
                    )?;
                    let mut tail = sc;
                    let mut lead = outer_prod;
                    for d in (0..self.num_dims - 1).rev() {
                        let sd = self.grid_shape[d];
                        lead /= sd;
                        let b_lead = batch * lead;
                        let b_fft = b_lead * tail;
                        encode_transpose_target(
                            target,
                            kernels,
                            scratch,
                            scratch_offset,
                            scratch,
                            trans_off,
                            sd,
                            tail,
                            b_lead,
                        )?;
                        outer_plans[d].encode_passes_target(
                            target,
                            scratch,
                            trans_off,
                            Some(scratch),
                            fft_inner_off,
                            b_fft,
                            false,
                            1.0,
                        )?;
                        encode_transpose_target(
                            target,
                            kernels,
                            scratch,
                            trans_off,
                            scratch,
                            scratch_offset,
                            tail,
                            sd,
                            b_lead,
                        )?;
                        tail *= sd;
                    }
                }
            }
            target.launch_1d(
                &kernels.torus_gather_tones,
                &[
                    (scratch, scratch_offset),
                    (&self.dev_tone_map, 0),
                    (dev_spec, spec_offset),
                ],
                &map_params,
                total_tones,
            )?;
        }
        Ok(())
    }

    fn validate_device_io(
        &self,
        dev_spec: &HipBuffer,
        dev_samples: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let prec = self.gpu_precision();
        let need_spec = batch
            .checked_mul(self.num_tones())
            .and_then(|v| v.checked_mul(prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let need_samp = batch
            .checked_mul(self.s_total)
            .and_then(|v| v.checked_mul(prec.real_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, need_scr) = self.checked_scratch_layout(batch)?;
        if dev_spec.logical_bytes() < need_spec
            || dev_samples.logical_bytes() < need_samp
            || scratch.logical_bytes() < need_scr
        {
            return Err(HipError::InvalidArgument {
                message: format!("HipTorusPlanNd::{op} buffer capacity too small"),
            }
            .into());
        }
        Ok(())
    }

    /// Execute batched inverse N-D torus transform directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-pass DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn ifft_real_batch_device(
        &self,
        dev_spec: &HipBuffer,
        dev_samples: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(
            dev_spec,
            dev_samples,
            scratch,
            batch,
            "ifft_real_batch_device",
        )?;
        let key = GraphCacheKey::from_3(
            1,
            batch,
            dev_spec.device_addr(),
            dev_samples.device_addr(),
            scratch.device_addr(),
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_ifft_target(
                        &mut target,
                        TorusIo::zero(dev_spec, dev_samples, scratch),
                        batch,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_ifft_target(
                &mut target,
                TorusIo::zero(dev_spec, dev_samples, scratch),
                batch,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Execute batched forward N-D torus transform directly on VRAM-resident buffers (zero PCIe DMA),
    /// auto-caching the multi-pass DAG in a `HipGraphExec` when supported.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or execution fails.
    pub fn fft_real_batch_device(
        &self,
        dev_samples: &HipBuffer,
        dev_spec: &mut HipBuffer,
        scratch: &mut HipBuffer,
        batch: usize,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_io(
            dev_spec,
            dev_samples,
            scratch,
            batch,
            "fft_real_batch_device",
        )?;
        let key = GraphCacheKey::from_3(
            2,
            batch,
            dev_samples.device_addr(),
            dev_spec.device_addr(),
            scratch.device_addr(),
            0,
        );
        // SAFETY: Borrowed buffers stay live and exclusive through synchronous graph replay.
        if let Some(ms) = unsafe {
            self.graph_cache
                .launch_or_capture_sync(self.context(), flight, key, |cap_flight| {
                    let mut target = DispatchTarget::Flight(cap_flight);
                    self.encode_fft_target(
                        &mut target,
                        TorusIo::zero(dev_spec, dev_samples, scratch),
                        batch,
                    )
                })?
        } {
            return Ok(ms);
        }
        flight.record_start()?;
        let mut target = DispatchTarget::Flight(flight);
        // SAFETY: Validated buffers stay live through `flight.synchronize()`.
        unsafe {
            self.encode_fft_target(
                &mut target,
                TorusIo::zero(dev_spec, dev_samples, scratch),
                batch,
            )?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }

    /// Capture the full batched N-D inverse torus transform into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_ifft_graph(
        &self,
        dev_spec: &HipBuffer,
        dev_samples: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_spec, dev_samples, scratch, batch, "capture_ifft_graph")?;
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_ifft_target(
                    target,
                    TorusIo::zero(dev_spec, dev_samples, scratch),
                    batch,
                )
            }
        })
    }

    /// Capture the full batched N-D forward torus transform into a replayable [`HipCapturedPlan`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if buffers are too small or capture fails.
    pub fn capture_fft_graph(
        &self,
        dev_samples: &HipBuffer,
        dev_spec: &HipBuffer,
        scratch: &HipBuffer,
        batch: usize,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_io(dev_spec, dev_samples, scratch, batch, "capture_fft_graph")?;
        HipCapturedPlan::capture(self.context(), |target| {
            // SAFETY: Caller guarantees `self` and buffers outlive all launches.
            unsafe {
                self.encode_fft_target(target, TorusIo::zero(dev_spec, dev_samples, scratch), batch)
            }
        })
    }

    /// Synthesize a batch of N-D real torus waveforms using `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn ifft_real_batch_with(
        &self,
        spec_batch: &[Complex<S>],
        out_samples: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        let k = self.num_tones();
        if !spec_batch.len().is_multiple_of(k) {
            return Err(FftError::BatchLengthMismatch {
                stride: k,
                actual: spec_batch.len(),
            }
            .into());
        }
        let batch = spec_batch.len() / k;
        let expected_out = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;
        if out_samples.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }
        if batch == 0 {
            return Ok(());
        }

        let prec = self.gpu_precision();
        let in_bytes = spec_batch
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = out_samples
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scratch_bytes) = self.checked_scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_spec, dev_samples, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("N-D torus scratch");
        S::pack_complex_pinned(prec, spec_batch, pin_in);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_spec, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_ifft_target(
                &mut target,
                TorusIo::zero(dev_spec, dev_samples, scratch),
                batch,
            )?;
            flight.download_async(dev_samples, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_real_pinned(prec, pin_out, out_samples);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Analyze a batch of N-D real torus waveforms into canonical Fourier coefficients using `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] on mismatched lengths, or [`HipFftError::Hip`].
    pub fn fft_real_batch_with(
        &self,
        samples_batch: &[S],
        spec_out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if !samples_batch.len().is_multiple_of(self.s_total) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.s_total,
                actual: samples_batch.len(),
            }
            .into());
        }
        let batch = samples_batch.len() / self.s_total;
        let k = self.num_tones();
        let expected_out = batch.checked_mul(k).ok_or(FftError::SizeOverflow)?;
        if spec_out.len() != expected_out {
            return Err(SpectralError::LengthMismatch {
                expected: expected_out,
                actual: spec_out.len(),
            }
            .into());
        }
        if batch == 0 {
            return Ok(());
        }

        let prec = self.gpu_precision();
        let in_bytes = samples_batch
            .len()
            .checked_mul(prec.real_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let out_bytes = spec_out
            .len()
            .checked_mul(prec.complex_bytes())
            .ok_or(FftError::SizeOverflow)?;
        let (_, _, scratch_bytes) = self.checked_scratch_layout(batch)?;

        let (flight, pin_in, pin_out, dev_samples, dev_spec, scratch) =
            ws.acquire_io(in_bytes, out_bytes, in_bytes, out_bytes, scratch_bytes)?;
        let scratch = scratch.expect("N-D torus scratch");
        S::pack_real_pinned(prec, samples_batch, pin_in);

        flight.record_start()?;
        // SAFETY: Pooled buffers remain alive until `flight.synchronize()`.
        unsafe {
            flight.upload_async(pin_in, dev_samples, in_bytes)?;
            let mut target = DispatchTarget::Flight(flight);
            self.encode_fft_target(
                &mut target,
                TorusIo::zero(dev_spec, dev_samples, scratch),
                batch,
            )?;
            flight.download_async(dev_spec, pin_out, out_bytes)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        let elapsed = flight.elapsed_ms().ok();
        S::unpack_complex_pinned(prec, pin_out, spec_out);
        ws.set_last_gpu_ms(elapsed);
        Ok(())
    }

    /// Synthesize one N-D real torus waveform using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn ifft_real_with(
        &self,
        spec: &[Complex<S>],
        out_samples: &mut [S],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if spec.len() != self.num_tones() {
            return Err(SpectralError::LengthMismatch {
                expected: self.num_tones(),
                actual: spec.len(),
            }
            .into());
        }
        self.ifft_real_batch_with(spec, out_samples, ws)
    }

    /// Analyze one N-D real torus waveform using a reusable [`HipWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn fft_real_with(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
        ws: &mut HipWorkspace,
    ) -> Result<(), HipFftError> {
        if samples.len() != self.s_total {
            return Err(SpectralError::LengthMismatch {
                expected: self.s_total,
                actual: samples.len(),
            }
            .into());
        }
        self.fft_real_batch_with(samples, spec_out, ws)
    }

    /// Convenience allocating inverse N-D torus transform.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn ifft_real(&self, spec: &[Complex<S>]) -> Result<Vec<S>, HipFftError> {
        let mut out = vec![S::ZERO; self.s_total];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.ifft_real_with(spec, &mut out, &mut ws)?;
        Ok(out)
    }

    /// Convenience allocating forward N-D torus transform.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Spectral`] or [`HipFftError::Hip`].
    pub fn fft_real(&self, samples: &[S]) -> Result<Vec<Complex<S>>, HipFftError> {
        let mut out = vec![Complex::new(S::ZERO, S::ZERO); self.num_tones()];
        let mut ws = HipWorkspace::with_context(self.context())?;
        self.fft_real_with(samples, &mut out, &mut ws)?;
        Ok(out)
    }
}
