//! Shared GPU torus execution methods: UMA shared-buffer, cached-ICB batched, workspace-pooled,
//! and double-buffered asynchronous streaming dispatch.

use broomstick_complex::Complex;
use cauldrun_metal::{MetalError, SharedMetalBuffer};
use furrier_core::FftError;

use crate::MetalFftError;
use crate::graph::{GraphBuffer, GraphScratch, double_buffer_metal_stream};
use crate::msl::TorusParams;
use crate::plan1d::{OwnedIcbKey, PassRecorder, SUB_BUFFER_ALIGN, checked_align_up, to_u32};
use crate::scalar::MetalScalar;
use crate::workspace::MetalWorkspace;

use super::engine::{TorusCore, TorusPassArgs, TorusScratch};

struct TorusIfftSlot {
    spec_buf: SharedMetalBuffer,
    real_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

struct TorusFftSlot {
    real_buf: SharedMetalBuffer,
    spec_buf: SharedMetalBuffer,
    scratch_buf: SharedMetalBuffer,
}

impl<S: MetalScalar> TorusCore<S> {
    pub(super) fn ifft_real_shared(
        &self,
        spec: &SharedMetalBuffer,
        real_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_tones = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let need_tones = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        if spec.logical_bytes() < need_tones {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan tone spectrum input"
                    .into(),
            }
            .into());
        }

        if real_out.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan real sample output".into(),
            }
            .into());
        }

        if scratch.logical_bytes() < need_scratch {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan scratch".into(),
            }
            .into());
        }

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

        let real_ref: &SharedMetalBuffer = &*real_out;
        let scratch_ref: &SharedMetalBuffer = &*scratch;
        let scratch_gb = GraphBuffer::External(scratch_ref);
        let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

        let params = TorusParams {
            num_tones: num_tones_u32,
            spec_buf_len: spec_buf_u32,
            batch: batch_u32,
            _pad0: 0,
            inv_s_hi: 1.0,
            inv_s_lo: 0.0,
            _pad1: 0,
            _pad2: 0,
        };

        let mut rec = PassRecorder::new();
        self.encode_ifft_passes(
            GraphBuffer::External(spec),
            GraphBuffer::External(real_ref),
            TorusScratch {
                buf: scratch_gb,
                inner: inner_buf,
                half_bytes,
            },
            TorusPassArgs {
                batch,
                count: total_spec,
                params,
            },
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    pub(super) fn fft_real_shared(
        &self,
        samples_work: &mut SharedMetalBuffer,
        spec_out: &mut SharedMetalBuffer,
        scratch: &mut SharedMetalBuffer,
        batch: usize,
    ) -> Result<(), MetalFftError> {
        if batch == 0 {
            return Ok(());
        }

        let total_tones = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let need_real = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_tones = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        if samples_work.logical_bytes() < need_real {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan real sample input".into(),
            }
            .into());
        }

        if spec_out.logical_bytes() < need_tones {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan tone spectrum output"
                    .into(),
            }
            .into());
        }

        if scratch.logical_bytes() < need_scratch {
            return Err(MetalError::InvalidArgument {
                message: "SharedMetalBuffer too small for MetalTorusPlan scratch".into(),
            }
            .into());
        }

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

        let samples_ref: &SharedMetalBuffer = &*samples_work;
        let spec_ref: &SharedMetalBuffer = &*spec_out;
        let scratch_ref: &SharedMetalBuffer = &*scratch;
        let scratch_gb = GraphBuffer::External(scratch_ref);
        let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

        let params = TorusParams {
            num_tones: num_tones_u32,
            spec_buf_len: spec_buf_u32,
            batch: batch_u32,
            _pad0: 0,
            inv_s_hi: self.inv_s_scale[0],
            inv_s_lo: self.inv_s_scale[1],
            _pad1: 0,
            _pad2: 0,
        };

        let mut rec = PassRecorder::new();
        self.encode_fft_passes(
            GraphBuffer::External(samples_ref),
            GraphBuffer::External(spec_ref),
            TorusScratch {
                buf: scratch_gb,
                inner: inner_buf,
                half_bytes,
            },
            TorusPassArgs {
                batch,
                count: total_tones,
                params,
            },
            &mut rec,
        )?;

        // SAFETY: All buffers are exclusively borrowed and verified large enough.
        unsafe { rec.execute(self.ctx)? };
        Ok(())
    }

    pub(super) fn ifft_real_batch(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
    ) -> Result<(), MetalFftError> {
        if !specs.len().is_multiple_of(self.num_tones) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_tones,
                actual: specs.len(),
            }
            .into());
        }

        let batch = specs.len() / self.num_tones;
        let expected_out = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        if out_samples.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let total_tones = specs.len();
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = out_samples.len();

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let spec_bytes = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

        let params = TorusParams {
            num_tones: num_tones_u32,
            spec_buf_len: spec_buf_u32,
            batch: batch_u32,
            _pad0: 0,
            inv_s_hi: 1.0,
            inv_s_lo: 0.0,
            _pad1: 0,
            _pad2: 0,
        };

        let key = OwnedIcbKey {
            op_tag: 0,
            batch,
            flags: 0,
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `TorusCore`, and every constant buffer in
        // `TorusCore` and its RFFT backend is heap-pinned in `Box`.
        unsafe {
            let mut io = (specs, out_samples);
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [spec_bytes, real_bytes, need_scratch],
                &mut io,
                |bufs, rec| {
                    let spec_gb = GraphBuffer::External(bufs[0].expect("allocated spec buffer"));
                    let real_gb = GraphBuffer::External(bufs[1].expect("allocated real buffer"));
                    let scratch_gb =
                        GraphBuffer::External(bufs[2].expect("allocated scratch buffer"));
                    let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

                    self.encode_ifft_passes(
                        spec_gb,
                        real_gb,
                        TorusScratch {
                            buf: scratch_gb,
                            inner: inner_buf,
                            half_bytes,
                        },
                        TorusPassArgs {
                            batch,
                            count: total_spec,
                            params,
                        },
                        rec,
                    )
                },
                |io, bufs| {
                    S::upload_complex(io.0, bufs[0].as_deref_mut().expect("spec buffer"));
                },
                |io, bufs| {
                    S::download_real(bufs[1].as_deref().expect("real buffer"), io.1);
                },
            )
        }
    }

    pub(super) fn fft_real_batch(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
    ) -> Result<(), MetalFftError> {
        if !samples.len().is_multiple_of(self.s_total) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.s_total,
                actual: samples.len(),
            }
            .into());
        }

        let batch = samples.len() / self.s_total;
        let expected_out = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if spec_out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: spec_out.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let total_tones = spec_out.len();
        let total_spec = batch
            .checked_mul(self.spec_buf_len)
            .ok_or(FftError::SizeOverflow)?;
        let total_real = samples.len();

        let num_tones_u32 = to_u32(self.num_tones)?;
        let spec_buf_u32 = to_u32(self.spec_buf_len)?;
        let batch_u32 = to_u32(batch)?;
        let _ = to_u32(total_tones)?;
        let _ = to_u32(total_spec)?;
        let _ = to_u32(total_real)?;

        let real_bytes = total_real
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = total_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let need_scratch = self.checked_scratch_bytes(batch)?;

        let half_raw = total_spec
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let half_bytes =
            checked_align_up(half_raw, SUB_BUFFER_ALIGN).ok_or(FftError::SizeOverflow)?;
        let rfft_sb = self.backend.checked_scratch_bytes(batch)?;

        let params = TorusParams {
            num_tones: num_tones_u32,
            spec_buf_len: spec_buf_u32,
            batch: batch_u32,
            _pad0: 0,
            inv_s_hi: self.inv_s_scale[0],
            inv_s_lo: self.inv_s_scale[1],
            _pad1: 0,
            _pad2: 0,
        };

        let key = OwnedIcbKey {
            op_tag: 1,
            batch,
            flags: 0,
        };

        // SAFETY: `self.icb_cache` is declared FIRST in `TorusCore`, and every constant buffer in
        // `TorusCore` and its RFFT backend is heap-pinned in `Box`.
        unsafe {
            let mut io = (samples, spec_out);
            self.icb_cache.execute_owned(
                self.ctx,
                key,
                [real_bytes, spec_bytes, need_scratch],
                &mut io,
                |bufs, rec| {
                    let real_gb = GraphBuffer::External(bufs[0].expect("allocated real buffer"));
                    let spec_gb = GraphBuffer::External(bufs[1].expect("allocated spec buffer"));
                    let scratch_gb =
                        GraphBuffer::External(bufs[2].expect("allocated scratch buffer"));
                    let inner_buf = (rfft_sb > 0).then_some(scratch_gb);

                    self.encode_fft_passes(
                        real_gb,
                        spec_gb,
                        TorusScratch {
                            buf: scratch_gb,
                            inner: inner_buf,
                            half_bytes,
                        },
                        TorusPassArgs {
                            batch,
                            count: total_tones,
                            params,
                        },
                        rec,
                    )
                },
                |io, bufs| {
                    S::upload_real(io.0, bufs[0].as_deref_mut().expect("real buffer"));
                },
                |io, bufs| {
                    S::download_complex(bufs[1].as_deref().expect("spec buffer"), io.1);
                },
            )
        }
    }

    pub(super) fn ifft_real_batch_with(
        &self,
        specs: &[Complex<S>],
        out_samples: &mut [S],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !specs.len().is_multiple_of(self.num_tones) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.num_tones,
                actual: specs.len(),
            }
            .into());
        }

        let batch = specs.len() / self.num_tones;
        let expected_out = batch
            .checked_mul(self.s_total)
            .ok_or(FftError::SizeOverflow)?;

        if out_samples.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: out_samples.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let spec_bytes = specs
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = out_samples
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (spec_buf, real_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(spec_bytes, real_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");

        S::upload_complex(specs, spec_buf);
        self.ifft_real_shared(spec_buf, real_buf, scratch, batch)?;
        S::download_real(real_buf, out_samples);

        Ok(())
    }

    pub(super) fn fft_real_batch_with(
        &self,
        samples: &[S],
        spec_out: &mut [Complex<S>],
        workspace: &mut MetalWorkspace,
    ) -> Result<(), MetalFftError> {
        if !samples.len().is_multiple_of(self.s_total) {
            return Err(FftError::BatchLengthMismatch {
                stride: self.s_total,
                actual: samples.len(),
            }
            .into());
        }

        let batch = samples.len() / self.s_total;
        let expected_out = batch
            .checked_mul(self.num_tones)
            .ok_or(FftError::SizeOverflow)?;

        if spec_out.len() != expected_out {
            return Err(FftError::LengthMismatch {
                expected: expected_out,
                actual: spec_out.len(),
            }
            .into());
        }

        if batch == 0 {
            return Ok(());
        }

        let real_bytes = samples
            .len()
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = spec_out
            .len()
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let sb = self.checked_scratch_bytes(batch)?;

        let (real_buf, spec_buf, scratch_opt) =
            workspace.acquire_io_and_scratch(real_bytes, spec_bytes, sb)?;
        let scratch = scratch_opt.expect("checked_scratch_bytes > 0 for batch > 0");

        S::upload_real(samples, real_buf);
        self.fft_real_shared(real_buf, spec_buf, scratch, batch)?;
        S::download_complex(spec_buf, spec_out);

        Ok(())
    }

    pub(super) fn ifft_real_stream_into(
        &self,
        specs: &[&[Complex<S>]],
        outputs: &mut [&mut [S]],
    ) -> Result<(), MetalFftError> {
        if specs.len() != outputs.len() {
            return Err(FftError::LengthMismatch {
                expected: specs.len(),
                actual: outputs.len(),
            }
            .into());
        }

        if specs.is_empty() {
            return Ok(());
        }

        for (&spec, out) in specs.iter().zip(outputs.iter()) {
            if spec.len() != self.num_tones {
                return Err(FftError::LengthMismatch {
                    expected: self.num_tones,
                    actual: spec.len(),
                }
                .into());
            }

            if out.len() != self.s_total {
                return Err(FftError::LengthMismatch {
                    expected: self.s_total,
                    actual: out.len(),
                }
                .into());
            }
        }

        let spec_bytes = self
            .num_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let real_bytes = self
            .s_total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(1)?;

        let mut slot0 = TorusIfftSlot {
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };
        let mut slot1 = TorusIfftSlot {
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };

        double_buffer_metal_stream! {
            ctx = self.ctx,
            count = specs.len(),
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                S::upload_complex(specs[idx], &mut slot.spec_buf);
            },
            encode = |slot, _idx, graph| {
                self.encode_ifft_shared(
                    GraphBuffer::External(&slot.spec_buf),
                    GraphBuffer::External(&slot.real_buf),
                    GraphScratch::Buffer(GraphBuffer::External(&slot.scratch_buf)),
                    1,
                    graph,
                )?;
            },
            download = |slot, idx| {
                S::download_real(&slot.real_buf, outputs[idx]);
            },
        };

        Ok(())
    }

    pub(super) fn fft_real_stream_into(
        &self,
        samples: &[&[S]],
        outputs: &mut [&mut [Complex<S>]],
    ) -> Result<(), MetalFftError> {
        if samples.len() != outputs.len() {
            return Err(FftError::LengthMismatch {
                expected: samples.len(),
                actual: outputs.len(),
            }
            .into());
        }

        if samples.is_empty() {
            return Ok(());
        }

        for (&samp, out) in samples.iter().zip(outputs.iter()) {
            if samp.len() != self.s_total {
                return Err(FftError::LengthMismatch {
                    expected: self.s_total,
                    actual: samp.len(),
                }
                .into());
            }

            if out.len() != self.num_tones {
                return Err(FftError::LengthMismatch {
                    expected: self.num_tones,
                    actual: out.len(),
                }
                .into());
            }
        }

        let real_bytes = self
            .s_total
            .checked_mul(S::REAL_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let spec_bytes = self
            .num_tones
            .checked_mul(S::COMPLEX_BYTES)
            .ok_or(FftError::SizeOverflow)?;
        let scratch_bytes = self.checked_scratch_bytes(1)?;

        let mut slot0 = TorusFftSlot {
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };
        let mut slot1 = TorusFftSlot {
            real_buf: self.ctx.alloc_shared_bytes(real_bytes.max(1))?,
            spec_buf: self.ctx.alloc_shared_bytes(spec_bytes.max(1))?,
            scratch_buf: self.ctx.alloc_shared_bytes(scratch_bytes.max(1))?,
        };

        double_buffer_metal_stream! {
            ctx = self.ctx,
            count = samples.len(),
            slot0 = slot0,
            slot1 = slot1,
            upload = |slot, idx| {
                S::upload_real(samples[idx], &mut slot.real_buf);
            },
            encode = |slot, _idx, graph| {
                self.encode_fft_shared(
                    GraphBuffer::External(&slot.real_buf),
                    GraphBuffer::External(&slot.spec_buf),
                    GraphScratch::Buffer(GraphBuffer::External(&slot.scratch_buf)),
                    1,
                    graph,
                )?;
            },
            download = |slot, idx| {
                S::download_complex(&slot.spec_buf, outputs[idx]);
            },
        };

        Ok(())
    }
}
