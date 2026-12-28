//! Device-resident VRAM execution, graph recording, and `HipGraphExec` capture for [`HipFftPlan`].

use cauldrun_hip::{HipBuffer, HipError, HipFlight};
use furrier_core::{Direction, FftError, Normalization};

use crate::HipFftError;
use crate::graph::{GraphCacheKey, HipCapturedPlan, HipFftGraph, HipGraphBuffer, HipGraphScratch};
use crate::scalar::HipScalar;

use super::{HipFftPlan, PlanKind};

impl<S: HipScalar> HipFftPlan<S> {
    fn validate_device_buffers(
        &self,
        data: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        op: &str,
    ) -> Result<(), HipFftError> {
        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan::{op} data buffer too small ({} < {need_data})",
                    data.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        if need_scratch > 0 {
            let avail = scratch.map_or(0, HipBuffer::logical_bytes);
            if avail < need_scratch {
                return Err(HipError::InvalidArgument {
                    message: format!(
                        "HipFftPlan::{op} scratch buffer too small ({avail} < {need_scratch})"
                    ),
                }
                .into());
            }
        }
        Ok(())
    }

    /// Asynchronously enqueue `batch` transforms in-place on VRAM `data` onto `flight` without
    /// synchronizing.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` or `scratch` is too small or launch fails.
    ///
    /// # Safety
    /// Caller must keep `self`, `data`, and `scratch` alive and race-free until `flight`
    /// synchronizes.
    pub unsafe fn enqueue_device(
        &self,
        data: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        self.validate_device_buffers(data, scratch.as_deref(), batch, "enqueue_device")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        // SAFETY: Caller guarantees buffer lifetimes through `flight` completion; sizes verified above.
        unsafe {
            self.encode_passes(
                flight,
                data,
                0,
                scratch.as_deref(),
                0,
                batch,
                inverse,
                scale,
            )
        }
    }

    /// Record `batch` in-place 1D complex FFTs into a composable [`HipFftGraph`], automatically
    /// aliasing transient scratch memory across graph steps when [`HipGraphScratch::Auto`] is used.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Fft`] on overflow, or [`HipFftError::Hip`] if buffer sizes are
    /// insufficient or operands belong to a different graph.
    pub fn encode_device<'b>(
        &'b self,
        data: impl Into<HipGraphBuffer<'b>>,
        scratch: impl Into<HipGraphScratch<'b>>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        graph: &mut HipFftGraph<'b>,
    ) -> Result<(), HipFftError> {
        if batch == 0 {
            return Ok(());
        }
        let data_buf = data.into();
        graph.validate_buffer(data_buf)?;
        let need_data = batch
            .checked_mul(self.len)
            .and_then(|v| v.checked_mul(self.prec.complex_bytes()))
            .ok_or(FftError::SizeOverflow)?;
        if data_buf.logical_bytes() < need_data {
            return Err(HipError::InvalidArgument {
                message: format!(
                    "HipFftPlan::encode_device data buffer too small ({} < {need_data})",
                    data_buf.logical_bytes()
                ),
            }
            .into());
        }
        let need_scratch = self.checked_scratch_bytes(batch)?;
        let scratch_buf =
            graph.resolve_scratch(scratch.into(), need_scratch, &[data_buf], "HipFftPlan")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        let mut ops = [data_buf, data_buf];
        let ops_slice = if let Some(sb) = scratch_buf {
            ops[1] = sb;
            &ops[..2]
        } else {
            &ops[..1]
        };
        graph.push_step(ops_slice, move |target, arena, offsets| {
            let (d_buf, d_off) = data_buf.resolve(arena, offsets)?;
            let (s_buf, s_off) = match scratch_buf {
                Some(sb) => {
                    let (b, o) = sb.resolve(arena, offsets)?;
                    (Some(b), o)
                }
                None => (None, 0),
            };
            // SAFETY: Graph lifetime `'b` guarantees `self`, external buffers, and arena stay alive.
            unsafe {
                self.encode_passes_target(target, d_buf, d_off, s_buf, s_off, batch, inverse, scale)
            }
        });
        Ok(())
    }

    /// Capture the full GPU FFT dispatch DAG (single-pass or multi-pass) over persistent VRAM
    /// buffers into a replayable [`HipCapturedPlan`] (`HipGraphExec` with automatic non-graph
    /// fallback).
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] if `data` or `scratch` is too small or graph capture fails.
    pub fn capture_device_graph(
        &self,
        data: &HipBuffer,
        scratch: Option<&HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
    ) -> Result<HipCapturedPlan, HipFftError> {
        self.validate_device_buffers(data, scratch, batch, "capture_device_graph")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        HipCapturedPlan::capture(self.ctx, |target| {
            // SAFETY: Caller upholds lifetime of `self`, `data`, and `scratch` across launches.
            unsafe { self.encode_passes_target(target, data, 0, scratch, 0, batch, inverse, scale) }
        })
    }

    /// Execute `batch` transforms directly in-place on device-resident VRAM `data` (zero PCIe DMA),
    /// automatically accelerating repeated multi-pass calls via an internal `HipGraphExec` cache
    /// when `ctx.supports_graphs()` is `true`.
    ///
    /// # Errors
    ///
    /// Returns [`HipFftError::Hip`] (`HipError::InvalidArgument`) if `data` or `scratch` is too
    /// small for `batch`, or if kernel launch / synchronization fails.
    pub fn process_device(
        &self,
        data: &mut HipBuffer,
        scratch: Option<&mut HipBuffer>,
        batch: usize,
        dir: Direction,
        norm: Normalization,
        flight: &HipFlight,
    ) -> Result<Option<f32>, HipFftError> {
        if batch == 0 {
            return Ok(Some(0.0));
        }
        self.validate_device_buffers(data, scratch.as_deref(), batch, "process_device")?;
        let inverse = matches!(dir, Direction::Inverse);
        let scale = norm.scale_factor(dir, self.len).unwrap_or(1.0);
        let scratch_ref = scratch.as_deref();

        // Auto-cache in HipGraphExec only for high-node-count plans (>= 4 launches: Stockham,
        // non-7-smooth FourStep, Bluestein); 1-3 pass fast paths launch directly on `flight` to
        // avoid ROCm per-graph AQL barrier overhead on short dispatches.
        if matches!(
            self.kind,
            PlanKind::Stockham { .. } | PlanKind::FourStep { .. } | PlanKind::Bluestein { .. }
        ) {
            let key = GraphCacheKey::from_3(
                1,
                batch,
                data.device_addr(),
                scratch_ref.map_or(0, HipBuffer::device_addr),
                0,
                (u64::from(inverse) << 2) | crate::graph::norm_tag(norm),
            );
            // SAFETY: `self`, `data`, and `scratch_ref` are actively borrowed and exclusively
            // held through `launch_or_capture_sync`'s internal `synchronize()`.
            if let Some(ms) = unsafe {
                self.graph_cache
                    .launch_or_capture_sync(self.ctx, flight, key, |cap_flight| {
                        self.encode_passes(
                            cap_flight,
                            data,
                            0,
                            scratch_ref,
                            0,
                            batch,
                            inverse,
                            scale,
                        )
                    })?
            } {
                return Ok(ms);
            }
        }

        flight.record_start()?;
        // SAFETY: `&mut HipBuffer` proofs guarantee exclusivity and disjointness; buffer sizes
        // were verified above and `flight.synchronize()` completes before returning.
        unsafe {
            self.encode_passes(flight, data, 0, scratch_ref, 0, batch, inverse, scale)?;
        }
        flight.record_end()?;
        flight.synchronize()?;
        Ok(flight.elapsed_ms().ok())
    }
}
