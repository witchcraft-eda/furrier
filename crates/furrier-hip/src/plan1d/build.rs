//! Plan construction, kernel dispatch selection, and twiddle table upload for [`HipFftPlan`].

use std::marker::PhantomData;
use std::sync::Arc;

use broomstick_complex::Complex64;
use cauldrun_hip::{HipContext, HipError};
use furrier_core::{FftError, next_fast_len};

use crate::HipFftError;
use crate::graph::PlanGraphCache;
use crate::kernels::{GpuPrecision, MAX_LDS_MIXED_STAGES, PrecisionKernels, lds_padded_cap};
use crate::scalar::{HipFftPrecision, HipScalar};

use super::helpers::{
    bluestein_chirp_f64, factor_7_smooth, fs_pass2_pipeline, fs_tile_block_pcap, split_composite,
    to_u32, twiddle_f64,
};
use super::{FourStepWave32Data, GpuStage, HipFftPlan, PlanKind, ThreeStepData};

impl<S: HipScalar> HipFftPlan<S> {
    /// Construct a GPU 1D complex FFT plan for length `len >= 1` using [`HipFftPrecision::Auto`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] (`FftError::ZeroLength`) if `len == 0`,
    /// [`HipFftError::ExceedsGpuLimit`] if `len > u32::MAX`, or [`HipFftError::Hip`] if no HIP
    /// GPU is available (`CAULDRUN_DISABLE_HIP=1` or missing runtime).
    pub fn new(len: usize) -> Result<Self, HipFftError> {
        Self::with_precision(len, HipFftPrecision::Auto)
    }

    /// Construct a GPU 1D complex FFT plan with an explicit [`HipFftPrecision`] override.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::new`].
    pub fn with_precision(len: usize, precision: HipFftPrecision) -> Result<Self, HipFftError> {
        let ctx = HipContext::global().ok_or(HipError::Unavailable)?;
        Self::with_context_and_precision(ctx, len, precision)
    }

    /// Construct a GPU 1D complex FFT plan on a specific [`HipContext`] and [`HipFftPrecision`].
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`], [`HipFftError::ExceedsGpuLimit`], or [`HipFftError::Hip`].
    pub fn with_context_and_precision(
        ctx: &'static HipContext,
        len: usize,
        precision: HipFftPrecision,
    ) -> Result<Self, HipFftError> {
        if len == 0 {
            return Err(FftError::ZeroLength.into());
        }
        let _ = to_u32(len)?;
        let prec = S::resolve_precision(ctx, precision);
        let kernels = PrecisionKernels::for_precision(prec)?;
        let max_smem = ctx.info().shared_mem_per_block;

        if len == 1 {
            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind: PlanKind::Trivial,
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        // 1. Multi-FFT-per-block zero-LDS wave32 / Row-DPP kernels for N = 32..512
        //    (uses __constant__ TW512_TBL -> ZERO global twiddle loads, ZERO scratch!).
        let is_rdna4 = ctx.info().is_rdna4();
        if matches!(len, 32 | 64 | 128 | 256 | 512) {
            let (pipeline, ffts_per_blk, block_x, zero_lds) = match (len, prec, is_rdna4) {
                (32, _, _) => (Arc::clone(&kernels.fft_w32_32), 8u32, 256u32, true),
                (64, GpuPrecision::Fp32, true) => (Arc::clone(&kernels.fft_w32_64), 32, 256, true),
                (64, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_64), 32, 256, false)
                }
                (64, _, _) => (Arc::clone(&kernels.fft_w32_64), 16, 128, false),
                (128, GpuPrecision::Fp32, true) => {
                    (Arc::clone(&kernels.fft_w32_128), 32, 256, true)
                }
                (128, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_128), 16, 128, false)
                }
                (128, _, _) => (Arc::clone(&kernels.fft_w32_128), 8, 128, false),
                (256, GpuPrecision::Fp32, true) => {
                    (Arc::clone(&kernels.fft_w32_256), 16, 256, true)
                }
                (256, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_256), 8, 128, false)
                }
                (256, _, _) => (Arc::clone(&kernels.fft_w32_256), 4, 128, false),
                (512, GpuPrecision::Fp32, true) => (Arc::clone(&kernels.fft_w32_512), 8, 256, true),
                (512, GpuPrecision::Fp32, false) => {
                    (Arc::clone(&kernels.fft_w32_512), 4, 256, false)
                }
                (512, _, _) => (Arc::clone(&kernels.fft_w32_512), 2, 128, false),
                _ => unreachable!(),
            };
            let p_cap = if zero_lds {
                0
            } else {
                lds_padded_cap((ffts_per_blk as usize) * len)
            };
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Small {
                        pipeline,
                        ffts_per_blk,
                        block_x,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 2. Single-pass 1x SoA 64 KiB LDS kernels:
        //    N = 1024, 2048, 4096 (ALL precisions! DS/FP64 4096 uses exact 64 KiB swz4096!).
        if len == 1024 && prec == GpuPrecision::Fp32 && is_rdna4 {
            // RDNA 4 FP32 N=1024: 16x64 (bfly16 + fft64_dpp_8x8) via exact 32 KiB 0-conflict swz_16x64
            // (4 FFTs / 256-thr blk = 2 WGs/CU, 1 twiddle load + register recurrence!).
            let p_cap = 4 * 1024;
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                let mut host_tw = Vec::with_capacity(64);
                for lt in 0..64usize {
                    host_tw.push(twiddle_f64(lt, 1024));
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Lds {
                        pipeline: Arc::clone(&kernels.fft_w32_1024),
                        twiddles,
                        ffts_per_blk: 4,
                        block_x: 256,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }
        let w32_lds_spec = match (len, prec, is_rdna4) {
            (1024, GpuPrecision::Fp32, _) => Some((
                8usize,
                128usize,
                2u32,
                128u32,
                lds_padded_cap(2 * 1024),
                Arc::clone(&kernels.fft_w32_1024),
            )),
            (1024, _, _) => Some((
                4,
                256,
                1,
                128,
                lds_padded_cap(1024),
                Arc::clone(&kernels.fft_w32_1024),
            )),
            (2048, GpuPrecision::Fp32, _) => Some((
                8,
                256,
                1,
                128,
                lds_padded_cap(2048),
                Arc::clone(&kernels.fft_w32_2048),
            )),
            (2048, _, _) => Some((
                4,
                512,
                1,
                256,
                lds_padded_cap(2048),
                Arc::clone(&kernels.fft_w32_2048),
            )),
            (4096, GpuPrecision::Fp32, _) => kernels
                .fft_w32_4096
                .as_ref()
                .map(|p| (16, 256, 1, 256, lds_padded_cap(4096), Arc::clone(p))),
            (4096, _, _) => kernels
                .fft_w32_4096
                .as_ref()
                .map(|p| (8, 512, 1, 512, 4096, Arc::clone(p))),
            _ => None,
        };
        if let Some((r_last, m_last, ffts_per_blk, block_x, p_cap, pipeline)) = w32_lds_spec {
            let smem_bytes = p_cap * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                let mut host_tw = Vec::with_capacity((r_last - 1) * m_last);
                for e in 1..r_last {
                    for j in 0..m_last {
                        host_tw.push(twiddle_f64(e * j, len));
                    }
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Lds {
                        pipeline,
                        twiddles,
                        ffts_per_blk,
                        block_x,
                        p_cap: to_u32(p_cap)?,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 2b. Single-pass exact-64 KiB XOR-swizzled SoA LDS Stockham kernel for N = 8192 FP32
        //     (ZERO global scratch, half the VRAM traffic vs 2-pass 4-step!).
        if len == 8192
            && prec == GpuPrecision::Fp32
            && let Some(pipeline) = kernels.fft_w32_8192.as_ref()
        {
            let smem_bytes = 8192 * prec.complex_bytes();
            if max_smem == 0 || smem_bytes <= max_smem {
                let mut host_tw = Vec::with_capacity(7 * 256 + 3 * 2048);
                for e in 1..8usize {
                    for j in 0..256usize {
                        host_tw.push(twiddle_f64(e * j, 2048));
                    }
                }
                for e in 1..4usize {
                    for j in 0..2048usize {
                        host_tw.push(twiddle_f64(e * j, 8192));
                    }
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::Wave32Lds {
                        pipeline: Arc::clone(pipeline),
                        twiddles,
                        ffts_per_blk: 1,
                        block_x: 512,
                        p_cap: 8192,
                        smem_bytes,
                    },
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 3. Fused 2-pass 4-step Stockham LDS FFT for large powers of 2:
        //    4096 (DS/FP64), 8192 (DS/FP64), 16384..262144 (all precisions).
        //    FP32 prefers 512x64 (32K) and 512x128 (64K) for 78-VGPR 8-wave occupancy + 128B coalescing.
        let fs_spec = match (len, prec) {
            (4096, _) => Some((64usize, 64usize)),
            (8192, _) => Some((128, 64)),
            (16384, _) => Some((128, 128)),
            (32768, GpuPrecision::Fp32) => Some((512, 64)),
            (32768, _) => Some((256, 128)),
            (65536, GpuPrecision::Fp32) => Some((512, 128)),
            (65536, _) => Some((256, 256)),
            (131072, _) => Some((512, 256)),
            (262144, _) => Some((512, 512)),
            _ => None,
        };
        if let Some((n1, n2)) = fs_spec {
            let (tile1, block1, p_cap1) = fs_tile_block_pcap(ctx, n1, prec);
            let (tile2, block2, p_cap2) = fs_tile_block_pcap(ctx, n2, prec);
            let smem1 = p_cap1 * prec.complex_bytes();
            let smem2 = p_cap2 * prec.complex_bytes();
            if max_smem == 0 || (smem1 <= max_smem && smem2 <= max_smem) {
                let pass1 = match n1 {
                    64 => Arc::clone(&kernels.fft_fs_p1_64),
                    128 => Arc::clone(&kernels.fft_fs_p1_128),
                    256 => Arc::clone(&kernels.fft_fs_p1_256),
                    512 => Arc::clone(&kernels.fft_fs_p1_512),
                    _ => unreachable!(),
                };
                let pass2 = fs_pass2_pipeline(kernels, n2).expect("supported fs_p2 radix");
                let mut host_tw = Vec::with_capacity(len);
                for n2_i in 0..n2 {
                    for k1 in 0..n1 {
                        host_tw.push(twiddle_f64(n2_i * k1, len));
                    }
                }
                let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::FourStepWave32(Box::new(FourStepWave32Data {
                        n1,
                        n2,
                        pass1,
                        pass2,
                        tile1,
                        tile2,
                        block1,
                        block2,
                        p_cap1: to_u32(p_cap1)?,
                        p_cap2: to_u32(p_cap2)?,
                        smem1,
                        smem2,
                        twiddles,
                    })),
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 3b. 3-pass 3D-factored Stockham LDS FFT for huge powers of 2 (512K..4M -> 3 global passes!).
        let ts_spec = match len {
            524_288 => Some((128usize, 64usize, 64usize)),
            1_048_576 => Some((128, 128, 64)),
            2_097_152 => Some((128, 128, 128)),
            4_194_304 => Some((256, 128, 128)),
            _ => None,
        };
        if let Some((n1, n2, n3)) = ts_spec {
            let (tile1, block1, p_cap1) = fs_tile_block_pcap(ctx, n1, prec);
            let (tile2, block2, p_cap2) = fs_tile_block_pcap(ctx, n2, prec);
            let (tile3, block3, p_cap3) = fs_tile_block_pcap(ctx, n3, prec);
            let smem1 = p_cap1 * prec.complex_bytes();
            let smem2 = p_cap2 * prec.complex_bytes();
            let smem3 = p_cap3 * prec.complex_bytes();
            if max_smem == 0 || (smem1 <= max_smem && smem2 <= max_smem && smem3 <= max_smem) {
                let pass1 = match n1 {
                    64 => Arc::clone(&kernels.fft_3step_p1_64),
                    128 => Arc::clone(&kernels.fft_3step_p1_128),
                    256 => Arc::clone(&kernels.fft_3step_p1_256),
                    _ => unreachable!(),
                };
                let pass2 = match n2 {
                    64 => Arc::clone(&kernels.fft_3step_p2_64),
                    128 => Arc::clone(&kernels.fft_3step_p2_128),
                    _ => unreachable!(),
                };
                let pass3 = fs_pass2_pipeline(kernels, n3).expect("supported 3-step p3 radix");
                let mut host_a = Vec::with_capacity(n2 * n1);
                for i2 in 0..n2 {
                    for k1 in 0..n1 {
                        host_a.push(twiddle_f64(i2 * k1, n1 * n2));
                    }
                }
                let mut host_b = Vec::with_capacity(n3 * n1);
                for i3 in 0..n3 {
                    for k1 in 0..n1 {
                        host_b.push(twiddle_f64(i3 * k1, len));
                    }
                }
                let mut host_c = Vec::with_capacity(n3 * n2);
                for i3 in 0..n3 {
                    for k2 in 0..n2 {
                        host_c.push(twiddle_f64(i3 * k2, n2 * n3));
                    }
                }
                let tw_a = S::upload_complex_table(ctx, prec, &host_a)?;
                let tw_b = S::upload_complex_table(ctx, prec, &host_b)?;
                let tw_c = S::upload_complex_table(ctx, prec, &host_c)?;
                return Ok(Self {
                    len,
                    ctx,
                    prec,
                    kernels,
                    kind: PlanKind::ThreeStep(Box::new(ThreeStepData {
                        n1,
                        n2,
                        n3,
                        pass1,
                        pass2,
                        pass3,
                        tile1,
                        tile2,
                        tile3,
                        block1,
                        block2,
                        block3,
                        p_cap1: to_u32(p_cap1)?,
                        p_cap2: to_u32(p_cap2)?,
                        p_cap3: to_u32(p_cap3)?,
                        smem1,
                        smem2,
                        smem3,
                        tw_a,
                        tw_b,
                        tw_c,
                    })),
                    graph_cache: PlanGraphCache::new(),
                    _scalar: PhantomData,
                });
            }
        }

        // 4. General 7-smooth lengths: 32-bank conflict-free SoA LDS mixed-radix or global Stockham.
        if let Some(radices) = factor_7_smooth(len) {
            let mut stages = Vec::with_capacity(radices.len());
            let mut host_tw: Vec<(f64, f64)> = Vec::new();
            let mut m = 1usize;

            for radix in radices {
                let r = radix.factor();
                let rm = r * m;
                let q = len / rm;
                let tw_offset = host_tw.len();
                for j in 0..m {
                    for t in 1..r {
                        host_tw.push(twiddle_f64(t * j, rm));
                    }
                }
                stages.push(GpuStage {
                    radix,
                    m,
                    q,
                    tw_offset,
                });
                m = rm;
            }

            let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            let smem_bytes = lds_padded_cap(2 * len) * prec.complex_bytes();
            let wave = ctx.info().wavefront_size.max(32);
            let max_blk = kernels.fft_lds_mixed.max_threads_per_block().min(256) as u32;

            let kind = if len <= prec.lds_mixed_max_len()
                && stages.len() <= MAX_LDS_MIXED_STAGES
                && (max_smem == 0 || smem_bytes <= max_smem)
            {
                let max_bf = stages
                    .iter()
                    .map(|s| len / s.radix.factor())
                    .max()
                    .unwrap_or(1);
                let target = max_bf.min(max_blk as usize) as u32;
                let block_x = target.next_multiple_of(wave).clamp(wave, max_blk.max(wave));
                PlanKind::LdsMixed {
                    stages,
                    twiddles,
                    block_x,
                    smem_bytes,
                }
            } else {
                PlanKind::Stockham { stages, twiddles }
            };

            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind,
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        // 5. Non-7-smooth composite lengths: 4-step Cooley-Tukey.
        if let Some((n1, n2)) = split_composite(len) {
            let plan1 = Box::new(Self::with_context_and_precision(ctx, n1, precision)?);
            let plan2 = Box::new(Self::with_context_and_precision(ctx, n2, precision)?);
            let mut host_tw = Vec::with_capacity(len);
            for i2 in 0..n2 {
                for k1 in 0..n1 {
                    host_tw.push(twiddle_f64(i2 * k1, len));
                }
            }
            let twiddles = S::upload_complex_table(ctx, prec, &host_tw)?;
            return Ok(Self {
                len,
                ctx,
                prec,
                kernels,
                kind: PlanKind::FourStep {
                    n1,
                    n2,
                    plan1,
                    plan2,
                    twiddles,
                },
                graph_cache: PlanGraphCache::new(),
                _scalar: PhantomData,
            });
        }

        // 6. Prime >= 11: Bluestein over smallest 7-smooth length >= 2*len - 1.
        let min_conv = len
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .ok_or(FftError::SizeOverflow)?;
        let fft_len = next_fast_len(min_conv);
        if fft_len < min_conv || fft_len == usize::MAX {
            return Err(FftError::SizeOverflow.into());
        }
        let _ = to_u32(fft_len)?;
        let inner = Box::new(Self::with_context_and_precision(ctx, fft_len, precision)?);

        let chirp_host: Vec<(f64, f64)> = (0..len).map(|i| bluestein_chirp_f64(i, len)).collect();
        let chirp = S::upload_complex_table(ctx, prec, &chirp_host)?;

        let cpu_inner = furrier_core::FftPlan::<f64>::new(fft_len)?;
        let mut kernel_c64 = vec![Complex64::new(0.0, 0.0); fft_len];
        kernel_c64[0] = Complex64::new(1.0, 0.0);
        for m in 1..len {
            let (re, im) = chirp_host[m];
            let c = Complex64::new(re, -im);
            kernel_c64[m] = c;
            kernel_c64[fft_len - m] = c;
        }
        cpu_inner.forward_in_place(&mut kernel_c64)?;
        let inv_m = 1.0 / (fft_len as f64);
        let kernel_host: Vec<(f64, f64)> = kernel_c64
            .iter()
            .map(|z| (z.re * inv_m, z.im * inv_m))
            .collect();
        let kernel_fft_scaled = S::upload_complex_table(ctx, prec, &kernel_host)?;

        Ok(Self {
            len,
            ctx,
            prec,
            kernels,
            kind: PlanKind::Bluestein {
                fft_len,
                chirp,
                kernel_fft_scaled,
                inner,
            },
            graph_cache: PlanGraphCache::new(),
            _scalar: PhantomData,
        })
    }
}
