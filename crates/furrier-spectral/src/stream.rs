//! Lock-free ring-buffered streaming convolution (`UPOLS` / `NUPOLS`) in `#![no_std]` + `alloc`
//! with `#![forbid(unsafe_code)]` and zero heap allocations per processed block.
//!
//! - [`LockFreeRingBuffer`]: Wait-free single-producer / single-consumer (`SPSC`) atomic ring
//!   buffer for `f32`/`f64` real-time sample streams with zero locks and zero `unsafe` code.
//! - [`NupolsConvolver`]: Gardner geometric **Non-Uniform Partitioned Overlap-Save** (`NUPOLS`)
//!   real-time FIR convolver achieving fixed `min_block_size` algorithmic latency over arbitrarily
//!   long impulse responses with exact linear-convolution parity (`< 1e-13` in `f64`) and zero
//!   warm heap allocations in [`NupolsConvolver::process_block_with`] and
//!   [`NupolsConvolver::process_block_with_stack`].
//! - [`StreamingConvolver`]: Lock-free ring-buffered streaming wrapper combining
//!   [`LockFreeRingBuffer`] queues with [`NupolsConvolver`] for decoupled producer/consumer
//!   real-time audio and RF pipelines.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use broomstick_core::Float;
use dyn_stack::{MemStack, StackReq};
use furrier_core::FftWorkspace;

use crate::SpectralError;
use crate::streaming::PartitionedConvolver;

// ============================================================================
// Wait-Free Safe SPSC Ring Buffer (`#![forbid(unsafe_code)]`)
// ============================================================================

/// 64-byte cache-line-padded wrapper preventing SPSC false sharing between producer `head` and
/// consumer `tail` indices.
#[repr(align(64))]
#[derive(Debug)]
struct CachePadded<T>(T);

/// Wait-free single-producer / single-consumer (`SPSC`) ring buffer for real-time `f32`/`f64`
/// sample streams.
///
/// Uses `Acquire`/`Release` atomic head/tail indices (isolated on separate 64-byte cache lines)
/// over atomic bit-storage slots so both [`Self::push_slice`] and [`Self::pop_slice`] execute
/// lock-free with zero heap allocations and `#![forbid(unsafe_code)]`.
#[derive(Debug)]
pub struct LockFreeRingBuffer<F: Float> {
    slots: Vec<AtomicU64>,
    mask: usize,
    capacity: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    _marker: PhantomData<F>,
}

impl<F: Float> LockFreeRingBuffer<F> {
    /// Allocate a wait-free ring buffer holding at least `min_capacity >= 1` samples
    /// (internally rounded up to a power of two for single-instruction bitmask wrap-around).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `min_capacity == 0` or overflows.
    pub fn new(min_capacity: usize) -> Result<Self, SpectralError> {
        if min_capacity == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "LockFreeRingBuffer capacity must be >= 1".into(),
            });
        }

        let cap = min_capacity.checked_next_power_of_two().ok_or_else(|| {
            SpectralError::InvalidParameter {
                message: format!("LockFreeRingBuffer capacity {min_capacity} overflowed"),
            }
        })?;

        let mut slots = Vec::with_capacity(cap);

        for _ in 0..cap {
            slots.push(AtomicU64::new(0));
        }

        Ok(Self {
            slots,
            mask: cap - 1,
            capacity: cap,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            _marker: PhantomData,
        })
    }

    /// Maximum number of samples storable simultaneously.
    #[must_use]
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Approximate number of samples currently buffered and ready to read.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    /// Returns `true` when no samples are buffered.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remaining free sample slots available for writing.
    #[must_use]
    #[inline]
    pub fn available_write(&self) -> usize {
        self.capacity.saturating_sub(self.len())
    }

    /// Push a single sample if space is available; returns `false` when full.
    #[inline]
    pub fn push(&self, sample: F) -> bool {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);

        if head.wrapping_sub(tail) >= self.capacity {
            return false;
        }

        self.slots[head & self.mask].store(sample.to_f64().to_bits(), Ordering::Relaxed);
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        true
    }

    /// Pop a single sample if available; returns `None` when empty.
    #[inline]
    pub fn pop(&self) -> Option<F> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);

        if head == tail {
            return None;
        }

        let bits = self.slots[tail & self.mask].load(Ordering::Relaxed);
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(F::from_f64(f64::from_bits(bits)))
    }

    /// Push as many samples from `src` as fit without blocking, returning the count written.
    pub fn push_slice(&self, src: &[F]) -> usize {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        let free = self.capacity.saturating_sub(head.wrapping_sub(tail));
        let count = src.len().min(free);

        for (i, &sample) in src.iter().take(count).enumerate() {
            let idx = head.wrapping_add(i) & self.mask;
            self.slots[idx].store(sample.to_f64().to_bits(), Ordering::Relaxed);
        }

        if count > 0 {
            self.head
                .0
                .store(head.wrapping_add(count), Ordering::Release);
        }

        count
    }

    /// Pop up to `dst.len()` buffered samples into `dst`, returning the count read.
    pub fn pop_slice(&self, dst: &mut [F]) -> usize {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        let avail = head.wrapping_sub(tail);
        let count = dst.len().min(avail);

        for (i, slot) in dst.iter_mut().take(count).enumerate() {
            let idx = tail.wrapping_add(i) & self.mask;
            let bits = self.slots[idx].load(Ordering::Relaxed);
            *slot = F::from_f64(f64::from_bits(bits));
        }

        if count > 0 {
            self.tail
                .0
                .store(tail.wrapping_add(count), Ordering::Release);
        }

        count
    }

    /// Reset the ring buffer to empty (must only be called when quiescent).
    pub fn clear(&self) {
        self.head.0.store(0, Ordering::Release);
        self.tail.0.store(0, Ordering::Release);
    }
}

// ============================================================================
// Non-Uniform Partitioned Overlap-Save (NUPOLS) Real-Time Convolver
// ============================================================================

/// Configuration for [`NupolsConvolver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NupolsConfig {
    /// Base streaming block size `B_0 >= 1` defining the fixed algorithmic latency.
    pub min_block_size: usize,

    /// Maximum partition block size for tail tiers (rounded down to a power-of-two multiple of
    /// `min_block_size`; default `min_block_size * 16`).
    pub max_block_size: usize,

    /// Minimum number of equal-sized partitions placed in each non-final geometric tier
    /// (`>= 2` to guarantee exact causal look-back without extra latency; default `2`).
    pub partitions_per_tier: usize,
}

impl NupolsConfig {
    /// Construct Gardner-schedule NUPOLS defaults with base block size `min_block_size` (`>= 1`),
    /// `max_block_size = min_block_size * 16`, and `partitions_per_tier = 2`.
    #[must_use]
    pub const fn new(min_block_size: usize) -> Self {
        Self {
            min_block_size,
            max_block_size: min_block_size.saturating_mul(16),
            partitions_per_tier: 2,
        }
    }

    /// Cap the largest tail tier block size (`>= min_block_size`).
    #[must_use]
    #[inline]
    pub const fn with_max_block_size(mut self, max_block_size: usize) -> Self {
        self.max_block_size = max_block_size;
        self
    }

    /// Set the number of partitions per non-final geometric tier (`>= 2`).
    #[must_use]
    #[inline]
    pub const fn with_partitions_per_tier(mut self, partitions_per_tier: usize) -> Self {
        self.partitions_per_tier = partitions_per_tier;
        self
    }
}

#[derive(Clone, Debug)]
struct NupolsTier<F: Float> {
    /// Tier UPOLS engine operating at block size `block_size = ratio * min_block_size`.
    convolver: PartitionedConvolver<F>,
    /// Block size ratio `B_t / B_0` (power of two `>= 1`).
    ratio: usize,
    /// Impulse response starting offset `d_t` in samples (`d_0 = 0`, `d_t >= B_t` for `t >= 1`).
    offset: usize,
    /// Pre-allocated tier input scratch (`len == B_t`) for reading from the shared input ring.
    in_buf: Vec<F>,
    /// Pre-allocated tier output FIFO (`len == B_t`), drained `B_0` samples per base block.
    out_buf: Vec<F>,
}

/// Real-time **Non-Uniform Partitioned Overlap-Save (`NUPOLS`)** FIR convolver (Gardner 1995).
///
/// Decomposes an arbitrarily long impulse response into geometrically growing frequency-domain
/// partition tiers (`B_0`, `2 B_0`, `4 B_0`, ...) so streaming latency remains locked at the
/// shortest block size `B_0` (`< 1 ms` at 48–192 kHz) while long impulse tails execute with far
/// fewer FFT passes per sample.
///
/// Every call to [`Self::process_block_with`] and [`Self::process_block_with_stack`] performs
/// strictly **zero heap allocations** and matches offline linear convolution to `< 1e-13` (`f64`).
#[derive(Clone, Debug)]
pub struct NupolsConvolver<F: Float> {
    min_block_size: usize,
    kernel_len: usize,
    tiers: Vec<NupolsTier<F>>,
    /// Circular history of past input samples needed by delayed tail tiers (`power-of-two` len).
    input_history: Vec<F>,
    history_mask: usize,
    total_samples_pushed: usize,
    block_counter: usize,
    /// Scratch buffer for Tier-0 direct block output (`len == min_block_size`).
    tier0_out: Vec<F>,
}

impl<F: Float> NupolsConvolver<F> {
    /// Construct a NUPOLS convolver for impulse response `kernel` and [`NupolsConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `kernel` is empty or `cfg` parameters are
    /// invalid.
    pub fn new(kernel: &[F], cfg: NupolsConfig) -> Result<Self, SpectralError> {
        if kernel.is_empty() {
            return Err(SpectralError::InvalidParameter {
                message: "NupolsConvolver requires a non-empty kernel".into(),
            });
        }

        if cfg.min_block_size == 0 {
            return Err(SpectralError::InvalidParameter {
                message: "NupolsConvolver min_block_size must be >= 1".into(),
            });
        }

        if cfg.max_block_size < cfg.min_block_size {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "NupolsConvolver max_block_size ({}) must be >= min_block_size ({})",
                    cfg.max_block_size, cfg.min_block_size
                ),
            });
        }

        if cfg.partitions_per_tier < 2 {
            return Err(SpectralError::InvalidParameter {
                message: format!(
                    "NupolsConvolver partitions_per_tier must be >= 2 for causal zero-added-latency scheduling, got {}",
                    cfg.partitions_per_tier
                ),
            });
        }

        let b0 = cfg.min_block_size;
        let mut tiers = Vec::new();
        let mut offset = 0_usize;
        let mut ratio = 1_usize;

        while offset < kernel.len() {
            let block_size = b0.saturating_mul(ratio);
            let next_block = block_size.saturating_mul(2);
            let can_grow = next_block <= cfg.max_block_size;
            let remaining = kernel.len() - offset;

            let tier_len = if can_grow {
                let budget = cfg.partitions_per_tier.saturating_mul(block_size);

                if remaining <= budget {
                    remaining
                } else {
                    budget
                }
            } else {
                remaining
            };

            let sub_kernel = &kernel[offset..offset + tier_len];
            let convolver = PartitionedConvolver::new(sub_kernel, block_size)?;

            tiers.push(NupolsTier {
                convolver,
                ratio,
                offset,
                in_buf: vec![F::ZERO; block_size],
                out_buf: vec![F::ZERO; block_size],
            });

            offset += tier_len;

            if can_grow {
                ratio *= 2;
            }
        }

        let max_history_needed = tiers
            .iter()
            .map(|t| t.offset + t.convolver.block_size())
            .max()
            .unwrap_or(b0)
            .max(b0 * 2);
        let history_len = max_history_needed
            .checked_next_power_of_two()
            .ok_or_else(|| SpectralError::InvalidParameter {
                message: "NupolsConvolver history buffer size overflowed".into(),
            })?;

        Ok(Self {
            min_block_size: b0,
            kernel_len: kernel.len(),
            tiers,
            input_history: vec![F::ZERO; history_len],
            history_mask: history_len - 1,
            total_samples_pushed: 0,
            block_counter: 0,
            tier0_out: vec![F::ZERO; b0],
        })
    }

    /// Base processing block size `B_0` (algorithmic latency in samples).
    #[must_use]
    #[inline]
    pub const fn block_size(&self) -> usize {
        self.min_block_size
    }

    /// Original impulse response length in samples.
    #[must_use]
    #[inline]
    pub const fn kernel_len(&self) -> usize {
        self.kernel_len
    }

    /// Number of geometric partition tiers created for this impulse response.
    #[must_use]
    #[inline]
    pub fn num_tiers(&self) -> usize {
        self.tiers.len()
    }

    /// Block size of each geometric partition tier (for diagnostics and scheduling budgets).
    #[must_use]
    pub fn tier_block_sizes(&self) -> Vec<usize> {
        self.tiers
            .iter()
            .map(|t| t.convolver.block_size())
            .collect()
    }

    /// Scratch requirement for [`Self::process_block_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        let mut req = StackReq::EMPTY;

        for tier in &self.tiers {
            req = req.or(tier.convolver.scratch_req());
        }

        req
    }

    /// Clear all delay-line histories and internal FIFOs to process a fresh signal.
    pub fn reset(&mut self) {
        for tier in &mut self.tiers {
            tier.convolver.reset();
            tier.in_buf.fill(F::ZERO);
            tier.out_buf.fill(F::ZERO);
        }

        self.input_history.fill(F::ZERO);
        self.total_samples_pushed = 0;
        self.block_counter = 0;
        self.tier0_out.fill(F::ZERO);
    }

    /// Process exactly one block of length `self.block_size()` into `output` using caller-supplied
    /// [`MemStack`] with strictly zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] if `input.len() != self.block_size()` or
    /// `output.len() != self.block_size()`, or [`SpectralError::Fft`] if `stack` is smaller than
    /// [`Self::scratch_req`].
    pub fn process_block_with_stack(
        &mut self,
        input: &[F],
        output: &mut [F],
        stack: &mut MemStack,
    ) -> Result<(), SpectralError> {
        let b0 = self.min_block_size;

        if input.len() != b0 {
            return Err(SpectralError::LengthMismatch {
                expected: b0,
                actual: input.len(),
            });
        }

        if output.len() != b0 {
            return Err(SpectralError::LengthMismatch {
                expected: b0,
                actual: output.len(),
            });
        }

        // 1. Tier 0 executes directly on the incoming block (offset == 0, ratio == 1).
        self.tiers[0]
            .convolver
            .process_block_with_stack(input, &mut self.tier0_out, stack)?;
        output.copy_from_slice(&self.tier0_out);

        // 2. Tail tiers (offset >= B_t): fire when `block_counter % ratio == 0` using causal
        // samples already stored in `input_history`, then add the active B_0 slice into `output`.
        let block_idx = self.block_counter;
        let current_sample_start = self.total_samples_pushed;

        for tier in self.tiers.iter_mut().skip(1) {
            let phase = block_idx % tier.ratio;

            if phase == 0 {
                let bt = tier.convolver.block_size();
                let start_time = (current_sample_start as isize) - (tier.offset as isize);

                for (i, slot) in tier.in_buf.iter_mut().enumerate().take(bt) {
                    let src_time = start_time + (i as isize);

                    if src_time < 0 {
                        *slot = F::ZERO;
                    } else {
                        *slot = self.input_history[(src_time as usize) & self.history_mask];
                    }
                }

                tier.convolver
                    .process_block_with_stack(&tier.in_buf, &mut tier.out_buf, stack)?;
            }

            let slice_start = phase * b0;
            let src = &tier.out_buf[slice_start..slice_start + b0];

            for (dst, &val) in output.iter_mut().zip(src.iter()) {
                *dst += val;
            }
        }

        // 3. Record current block in circular input history for future tail-tier evaluations.
        for (i, &sample) in input.iter().enumerate() {
            self.input_history[(current_sample_start + i) & self.history_mask] = sample;
        }

        self.total_samples_pushed += b0;
        self.block_counter += 1;

        Ok(())
    }

    /// Process exactly one block of length `self.block_size()` using a reusable [`FftWorkspace`]
    /// with zero warm heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::LengthMismatch`] on mismatched slice lengths, or
    /// [`SpectralError::Fft`] on FFT failure.
    pub fn process_block_with(
        &mut self,
        input: &[F],
        output: &mut [F],
        ws: &mut FftWorkspace,
    ) -> Result<(), SpectralError> {
        let req = self.scratch_req();
        let stack = ws.stack_for(req);
        self.process_block_with_stack(input, output, stack)
    }
}

// ============================================================================
// Ring-Buffered Real-Time Streaming Convolver
// ============================================================================

/// Decoupled lock-free ring-buffered streaming convolver pairing [`LockFreeRingBuffer`] input and
/// output queues with [`NupolsConvolver`].
///
/// Producers push arbitrary sample chunks via [`Self::push_input`], a real-time DSP worker calls
/// [`Self::pump_with_stack`] with zero heap allocations, and consumers drain convolved samples via
/// [`Self::pop_output`].
#[derive(Debug)]
pub struct StreamingConvolver<F: Float> {
    convolver: NupolsConvolver<F>,
    in_ring: LockFreeRingBuffer<F>,
    out_ring: LockFreeRingBuffer<F>,
    block_in: Vec<F>,
    block_out: Vec<F>,
}

impl<F: Float> StreamingConvolver<F> {
    /// Construct a ring-buffered streaming NUPOLS convolver with input/output ring capacities of
    /// at least `ring_capacity` samples (automatically padded to at least `4 * min_block_size`).
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::InvalidParameter`] if `kernel` or `cfg` is invalid.
    pub fn new(
        kernel: &[F],
        cfg: NupolsConfig,
        ring_capacity: usize,
    ) -> Result<Self, SpectralError> {
        let convolver = NupolsConvolver::new(kernel, cfg)?;
        let b0 = convolver.block_size();
        let min_cap = ring_capacity.max(b0.saturating_mul(4));
        let in_ring = LockFreeRingBuffer::new(min_cap)?;
        let out_ring = LockFreeRingBuffer::new(min_cap)?;

        Ok(Self {
            convolver,
            in_ring,
            out_ring,
            block_in: vec![F::ZERO; b0],
            block_out: vec![F::ZERO; b0],
        })
    }

    /// Borrow the underlying lock-free input ring buffer.
    #[must_use]
    #[inline]
    pub fn input_ring(&self) -> &LockFreeRingBuffer<F> {
        &self.in_ring
    }

    /// Borrow the underlying lock-free output ring buffer.
    #[must_use]
    #[inline]
    pub fn output_ring(&self) -> &LockFreeRingBuffer<F> {
        &self.out_ring
    }

    /// Push input samples into the lock-free input ring, returning the number accepted.
    #[inline]
    pub fn push_input(&self, samples: &[F]) -> usize {
        self.in_ring.push_slice(samples)
    }

    /// Drain convolved samples from the lock-free output ring, returning the number read.
    #[inline]
    pub fn pop_output(&self, dst: &mut [F]) -> usize {
        self.out_ring.pop_slice(dst)
    }

    /// Scratch requirement for [`Self::pump_with_stack`].
    #[must_use]
    pub fn scratch_req(&self) -> StackReq {
        self.convolver.scratch_req()
    }

    /// Process all complete `block_size` frames currently available in the input ring (whenever
    /// sufficient space exists in the output ring) with strictly zero heap allocations.
    ///
    /// Returns the number of blocks processed.
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] if `stack` is smaller than [`Self::scratch_req`].
    pub fn pump_with_stack(&mut self, stack: &mut MemStack) -> Result<usize, SpectralError> {
        let b0 = self.convolver.block_size();
        let mut blocks = 0_usize;

        while self.in_ring.len() >= b0 && self.out_ring.available_write() >= b0 {
            let read = self.in_ring.pop_slice(&mut self.block_in);
            debug_assert_eq!(read, b0);

            self.convolver
                .process_block_with_stack(&self.block_in, &mut self.block_out, stack)?;

            let written = self.out_ring.push_slice(&self.block_out);
            debug_assert_eq!(written, b0);
            blocks += 1;
        }

        Ok(blocks)
    }

    /// Process all complete available blocks using a reusable [`FftWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`SpectralError::Fft`] on FFT failure.
    pub fn pump_with(&mut self, ws: &mut FftWorkspace) -> Result<usize, SpectralError> {
        let req = self.scratch_req();
        let stack = ws.stack_for(req);
        self.pump_with_stack(stack)
    }

    /// Clear ring buffers and convolver history.
    pub fn reset(&mut self) {
        self.in_ring.clear();
        self.out_ring.clear();
        self.convolver.reset();
        self.block_in.fill(F::ZERO);
        self.block_out.fill(F::ZERO);
    }
}
