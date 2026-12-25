use std::marker::PhantomData;
use std::mem::MaybeUninit;

use broomstick_complex::Complex;
use broomstick_core::Float;
use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
use furrier_core::__internal::scale_slice;
use furrier_core::{DctPlan, DstPlan, FftPlan};

use crate::ParallelFftError;

#[derive(Clone, Copy)]
pub(crate) struct SendConstPtr<T>(*const T);

// SAFETY: Used strictly for concurrent read-only access to `T: Sync` backing buffers.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

// SAFETY: Raw pointer to `T: Sync` shared data can be sent across worker threads.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    pub(crate) const fn new(ptr: *const T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) const fn ptr(&self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SendMutPtr<T>(*mut T);

// SAFETY: Callers guarantee every worker writes strictly disjoint indices within the buffer.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

// SAFETY: Raw pointer to disjointly accessed `T: Send` elements can be sent across workers.
unsafe impl<T: Send> Send for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    pub(crate) const fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) const fn ptr(&self) -> *mut T {
        self.0
    }
}

/// Disjoint fiber access across a 3D volume `[d0, plane_size]` along axis 0.
pub(crate) struct DisjointFibersMut<'a, T> {
    ptr: *mut T,
    d0: usize,
    plane_size: usize,
    _marker: PhantomData<&'a mut [T]>,
}

// SAFETY: Each fiber index `k in 0..plane_size` touches strictly disjoint elements
// `i * plane_size + k` (`i in 0..d0`), and `T: Send` permits sharing across workers.
unsafe impl<T: Send> Sync for DisjointFibersMut<'_, T> {}

impl<'a, T: Copy> DisjointFibersMut<'a, T> {
    #[inline]
    pub(crate) fn new(slice: &'a mut [T], d0: usize, plane_size: usize) -> Self {
        assert_eq!(slice.len(), d0 * plane_size);

        Self {
            ptr: slice.as_mut_ptr(),
            d0,
            plane_size,
            _marker: PhantomData,
        }
    }

    /// Gather fiber `k` (`0..plane_size`) into `dst[0..d0]`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `k < self.plane_size`, `dst.len() == self.d0`, and no other thread
    /// concurrently writes to fiber `k`.
    #[inline]
    pub(crate) unsafe fn gather(&self, k: usize, dst: &mut [T]) {
        debug_assert!(k < self.plane_size && dst.len() == self.d0);

        for (i, slot) in dst.iter_mut().enumerate() {
            // SAFETY: `i * plane_size + k < d0 * plane_size == slice.len()`.
            *slot = unsafe { *self.ptr.add(i * self.plane_size + k) };
        }
    }

    /// Scatter `src[0..d0]` back to fiber `k` (`0..plane_size`).
    ///
    /// # Safety
    ///
    /// Caller must ensure `k < self.plane_size`, `src.len() == self.d0`, and no other thread
    /// concurrently accesses fiber `k`.
    #[inline]
    pub(crate) unsafe fn scatter(&self, k: usize, src: &[T]) {
        debug_assert!(k < self.plane_size && src.len() == self.d0);

        for (i, &val) in src.iter().enumerate() {
            // SAFETY: `i * plane_size + k < d0 * plane_size == slice.len()`.
            unsafe { *self.ptr.add(i * self.plane_size + k) = val };
        }
    }
}

/// Disjoint fiber access across an N-dimensional tensor viewed as `[outer, axis_len, inner]`.
pub(crate) struct DisjointNdFibersMut<'a, T> {
    ptr: *mut T,
    outer: usize,
    axis_len: usize,
    inner: usize,
    _marker: PhantomData<&'a mut [T]>,
}

// SAFETY: Each `(o, k)` pair (`o in 0..outer`, `k in 0..inner`) addresses strictly disjoint
// elements `o * (axis_len * inner) + i * inner + k` for `i in 0..axis_len`.
unsafe impl<T: Send> Sync for DisjointNdFibersMut<'_, T> {}

impl<'a, T: Copy> DisjointNdFibersMut<'a, T> {
    #[inline]
    pub(crate) fn new(slice: &'a mut [T], outer: usize, axis_len: usize, inner: usize) -> Self {
        assert_eq!(slice.len(), outer * axis_len * inner);

        Self {
            ptr: slice.as_mut_ptr(),
            outer,
            axis_len,
            inner,
            _marker: PhantomData,
        }
    }

    /// Gather fiber `(o, k)` into `dst[0..axis_len]`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `o < self.outer`, `k < self.inner`, `dst.len() == self.axis_len`,
    /// and exclusive access to fiber `(o, k)`.
    #[inline]
    pub(crate) unsafe fn gather(&self, o: usize, k: usize, dst: &mut [T]) {
        debug_assert!(o < self.outer && k < self.inner && dst.len() == self.axis_len);
        let base = o * (self.axis_len * self.inner) + k;

        for (i, slot) in dst.iter_mut().enumerate() {
            // SAFETY: `base + i * inner < outer * axis_len * inner == slice.len()`.
            *slot = unsafe { *self.ptr.add(base + i * self.inner) };
        }
    }

    /// Scatter `src[0..axis_len]` back to fiber `(o, k)`.
    ///
    /// # Safety
    ///
    /// Caller must ensure `o < self.outer`, `k < self.inner`, `src.len() == self.axis_len`,
    /// and exclusive access to fiber `(o, k)`.
    #[inline]
    pub(crate) unsafe fn scatter(&self, o: usize, k: usize, src: &[T]) {
        debug_assert!(o < self.outer && k < self.inner && src.len() == self.axis_len);
        let base = o * (self.axis_len * self.inner) + k;

        for (i, &val) in src.iter().enumerate() {
            // SAFETY: `base + i * inner < outer * axis_len * inner == slice.len()`.
            unsafe { *self.ptr.add(base + i * self.inner) = val };
        }
    }
}

/// Core parallel cache-blocked 8×8 tiled transpose from `rows x cols` (`src_stride`)
/// into `cols x rows` (`dst_stride`) over raw pointers.
///
/// # Safety
/// - Every source element `src[r * src_stride + c]` (`r < rows, c < cols`) must be initialized and readable.
/// - `dst` must point to a valid writable allocation of at least `cols * dst_stride` elements,
///   non-overlapping with `src`.
#[allow(clippy::too_many_arguments)]
unsafe fn par_transpose_strided_raw<T: Copy + Send + Sync>(
    scheduler: &WorkScheduler,
    src: *const T,
    src_stride: usize,
    dst: *mut T,
    dst_stride: usize,
    rows: usize,
    cols: usize,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    const STRIP: usize = 16;
    const TILE: usize = 8;

    let src_p = SendConstPtr::new(src);
    let dst_p = SendMutPtr::new(dst);
    let num_strips = cols.div_ceil(STRIP);

    scheduler.par_for_each_with_options(num_strips, opts, move |strip_idx, _| {
        let src_base = src_p.ptr();
        let dst_base = dst_p.ptr();
        let c_start = strip_idx * STRIP;
        let c_count = STRIP.min(cols - c_start);
        let mut tile = [[MaybeUninit::<T>::uninit(); TILE]; TILE];

        let mut c_rel = 0;

        while c_rel + TILE <= c_count {
            let c0 = c_start + c_rel;
            let mut r0 = 0;

            while r0 + TILE <= rows {
                for r in 0..TILE {
                    let s_off = (r0 + r) * src_stride + c0;
                    for (c, tile_col) in tile.iter_mut().enumerate() {
                        // SAFETY: `(r0 + r) < rows` and `c0 + c < cols`; caller guarantees initialized.
                        tile_col[r].write(unsafe { src_base.add(s_off + c).read() });
                    }
                }

                for (c, tile_col) in tile.iter().enumerate() {
                    let d_off = (c0 + c) * dst_stride + r0;
                    for (r, slot) in tile_col.iter().enumerate() {
                        // SAFETY: `tile[c][r]` initialized above; `(c0 + c)` is disjoint per strip.
                        unsafe {
                            dst_base.add(d_off + r).write(slot.assume_init());
                        }
                    }
                }

                r0 += TILE;
            }

            if r0 < rows {
                for r in r0..rows {
                    let s_off = r * src_stride + c0;
                    for c in 0..TILE {
                        // SAFETY: in-bounds initialized read and disjoint strip write.
                        unsafe {
                            let val = src_base.add(s_off + c).read();
                            dst_base.add((c0 + c) * dst_stride + r).write(val);
                        }
                    }
                }
            }

            c_rel += TILE;
        }

        if c_rel < c_count {
            let c0 = c_start + c_rel;
            let rem = c_count - c_rel;

            for r in 0..rows {
                let s_off = r * src_stride + c0;
                for c in 0..rem {
                    // SAFETY: in-bounds initialized read and disjoint strip write.
                    unsafe {
                        let val = src_base.add(s_off + c).read();
                        dst_base.add((c0 + c) * dst_stride + r).write(val);
                    }
                }
            }
        }
    })?;

    Ok(())
}

/// Parallel cache-blocked 8×8 tiled transpose from `rows x cols` (`src_stride`) into
/// `cols x rows` (`dst_stride`) without pre-initializing `dst`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn par_transpose_strided_uninit<T: Copy + Send + Sync>(
    scheduler: &WorkScheduler,
    src: &[T],
    src_stride: usize,
    dst: &mut [MaybeUninit<T>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    assert!(rows == 0 || (src_stride >= cols && src.len() >= (rows - 1) * src_stride + cols));
    assert!(cols == 0 || (dst_stride >= rows && dst.len() >= cols * dst_stride));

    // SAFETY: Bounds validated above; `src` is fully initialized and non-overlapping with `dst`.
    unsafe {
        par_transpose_strided_raw(
            scheduler,
            src.as_ptr(),
            src_stride,
            dst.as_mut_ptr().cast::<T>(),
            dst_stride,
            rows,
            cols,
            opts,
        )
    }
}

/// Parallel cache-blocked 8×8 tiled transpose from initialized prefix `rows x cols`
/// (`src_stride`) inside `&[MaybeUninit<T>]` into `&mut [T]` (`cols x rows`, `dst_stride`).
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows, c in 0..cols` must be initialized.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn par_transpose_strided_from_uninit<T: Copy + Send + Sync>(
    scheduler: &WorkScheduler,
    src: &[MaybeUninit<T>],
    src_stride: usize,
    dst: &mut [T],
    dst_stride: usize,
    rows: usize,
    cols: usize,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    assert!(rows == 0 || (src_stride >= cols && src.len() >= (rows - 1) * src_stride + cols));
    assert!(cols == 0 || (dst_stride >= rows && dst.len() >= cols * dst_stride));

    // SAFETY: Caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        par_transpose_strided_raw(
            scheduler,
            src.as_ptr().cast::<T>(),
            src_stride,
            dst.as_mut_ptr(),
            dst_stride,
            rows,
            cols,
            opts,
        )
    }
}

/// Parallel cache-blocked 8×8 tiled transpose from initialized prefix `rows x cols`
/// (`src_stride`) inside `&[MaybeUninit<T>]` into `&mut [MaybeUninit<T>]` (`cols x rows`, `dst_stride`).
///
/// # Safety
/// Every element `src[r * src_stride + c]` for `r in 0..rows, c in 0..cols` must be initialized.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn par_transpose_strided_uninit_to_uninit<T: Copy + Send + Sync>(
    scheduler: &WorkScheduler,
    src: &[MaybeUninit<T>],
    src_stride: usize,
    dst: &mut [MaybeUninit<T>],
    dst_stride: usize,
    rows: usize,
    cols: usize,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    assert!(rows == 0 || (src_stride >= cols && src.len() >= (rows - 1) * src_stride + cols));
    assert!(cols == 0 || (dst_stride >= rows && dst.len() >= cols * dst_stride));

    // SAFETY: Caller guarantees `src[..rows, ..cols]` is initialized; bounds checked above.
    unsafe {
        par_transpose_strided_raw(
            scheduler,
            src.as_ptr().cast::<T>(),
            src_stride,
            dst.as_mut_ptr().cast::<T>(),
            dst_stride,
            rows,
            cols,
            opts,
        )
    }
}

/// Copy initialized `&[MaybeUninit<T>]` into `&mut [T]` in parallel chunks.
///
/// # Safety
/// Every element of `src` must be initialized, and `src.len() == dst.len()`.
pub(crate) unsafe fn par_copy_from_uninit<T: Copy + Send + Sync>(
    scheduler: &WorkScheduler,
    src: &[MaybeUninit<T>],
    dst: &mut [T],
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    const CHUNK: usize = 4096;

    assert_eq!(src.len(), dst.len());

    let len = dst.len();
    if len == 0 {
        return Ok(());
    }

    let src_p = SendConstPtr::new(src.as_ptr().cast::<T>());
    let dst_p = SendMutPtr::new(dst.as_mut_ptr());
    let num_chunks = len.div_ceil(CHUNK);

    scheduler.par_for_each_with_options(num_chunks, opts, move |c, _| {
        let start = c * CHUNK;
        let count = CHUNK.min(len - start);

        // SAFETY: `start + count <= len`, ranges are disjoint per `c`, and `src` is initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(src_p.ptr().add(start), dst_p.ptr().add(start), count);
        }
    })?;

    Ok(())
}

/// Run `plan` in parallel across the initialized prefix `..plan.len()` of every `stride`-spaced row,
/// fusing optional SIMD `scale` multiplication while each row stays hot in L1 cache.
///
/// # Safety
/// For every `row in 0..num_rows`, `data[row * stride .. row * stride + plan.len()]` must be initialized.
pub(crate) unsafe fn par_fft_strided_uninit_rows<F: Float>(
    scheduler: &WorkScheduler,
    plan: &FftPlan<F>,
    data: &mut [MaybeUninit<Complex<F>>],
    stride: usize,
    direction: furrier_core::Direction,
    scale: Option<F>,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let active_len = plan.len();
    debug_assert!(stride >= active_len && data.len().is_multiple_of(stride));

    scheduler
        .dispatch(opts)
        .scratch(plan.scratch_req())
        .for_each_chunks_mut(data, stride, |_, raw, ctx| {
            // SAFETY: caller guarantees the first `active_len` elements of each row are initialized
            // and `stride >= active_len`.
            let row = unsafe {
                std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<Complex<F>>(), active_len)
            };

            plan.process_with_stack(row, direction, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");

            if let Some(s) = scale {
                scale_slice(row, s);
            }
        })?;

    Ok(())
}

/// Run a 1D DCT plan in parallel across the initialized prefix `..plan.len()` of every `stride`-spaced row.
///
/// # Safety
/// For every `row in 0..num_rows`, `data[row * stride .. row * stride + plan.len()]` must be initialized.
pub(crate) unsafe fn par_dct_strided_uninit_rows<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DctPlan<F>,
    data: &mut [MaybeUninit<F>],
    stride: usize,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let active_len = plan.len();
    debug_assert!(stride >= active_len && data.len().is_multiple_of(stride));

    scheduler
        .dispatch(opts)
        .scratch(plan.in_place_scratch_req())
        .for_each_chunks_mut(data, stride, |_, raw, ctx| {
            // SAFETY: caller guarantees the first `active_len` elements of each row are initialized.
            let row =
                unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<F>(), active_len) };

            plan.process_in_place_with_stack(row, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

/// Run a 1D DST plan in parallel across the initialized prefix `..plan.len()` of every `stride`-spaced row.
///
/// # Safety
/// For every `row in 0..num_rows`, `data[row * stride .. row * stride + plan.len()]` must be initialized.
pub(crate) unsafe fn par_dst_strided_uninit_rows<F: Float>(
    scheduler: &WorkScheduler,
    plan: &DstPlan<F>,
    data: &mut [MaybeUninit<F>],
    stride: usize,
    opts: DispatchOptions,
) -> Result<(), ParallelFftError> {
    let active_len = plan.len();
    debug_assert!(stride >= active_len && data.len().is_multiple_of(stride));

    scheduler
        .dispatch(opts)
        .scratch(plan.in_place_scratch_req())
        .for_each_chunks_mut(data, stride, |_, raw, ctx| {
            // SAFETY: caller guarantees the first `active_len` elements of each row are initialized.
            let row =
                unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<F>(), active_len) };

            plan.process_in_place_with_stack(row, ctx.stack)
                .expect("scheduler guaranteed scratch and valid length");
        })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use broomstick_complex::Complex64;
    use cauldrun_scheduler::{DispatchOptions, WorkScheduler};
    use furrier_core::{Direction, FftPlan};

    use super::{
        DisjointFibersMut, DisjointNdFibersMut, par_copy_from_uninit, par_fft_strided_uninit_rows,
        par_transpose_strided_from_uninit, par_transpose_strided_uninit,
        par_transpose_strided_uninit_to_uninit,
    };

    #[test]
    fn disjoint_fibers_aliasing_invariants() {
        let mut vol: Vec<usize> = (0..3 * 5).collect();

        {
            let fibers = DisjointFibersMut::new(&mut vol, 3, 5);
            let mut tmp = [0usize; 3];

            for k in 0..5 {
                // SAFETY: exclusive ownership of fiber `k`.
                unsafe {
                    fibers.gather(k, &mut tmp);

                    for v in &mut tmp {
                        *v += 1000;
                    }

                    fibers.scatter(k, &tmp);
                }
            }
        }

        for (i, &v) in vol.iter().enumerate() {
            assert_eq!(v, i + 1000);
        }

        // Verify ND fiber gather/scatter across `[2, 3, 4]` tensor.
        let mut nd: Vec<usize> = (0..2 * 3 * 4).collect();

        {
            let fibers = DisjointNdFibersMut::new(&mut nd, 2, 3, 4);
            let mut tmp = [0usize; 3];

            for o in 0..2 {
                for k in 0..4 {
                    // SAFETY: exclusive ownership of fiber `(o, k)`.
                    unsafe {
                        fibers.gather(o, k, &mut tmp);
                        for v in &mut tmp {
                            *v += 500;
                        }
                        fibers.scatter(o, k, &tmp);
                    }
                }
            }
        }

        for (i, &v) in nd.iter().enumerate() {
            assert_eq!(v, i + 500);
        }
    }

    #[test]
    fn par_uninit_transpose_copy_and_row_fft_soundness() {
        let sched = WorkScheduler::global();
        let opts = DispatchOptions::interactive();
        let (rows, cols) = (9usize, 11usize);
        let pad_stride = 12usize;
        let src: Vec<usize> = (0..rows * cols).collect();

        let mut mid = vec![MaybeUninit::<usize>::uninit(); cols * pad_stride];
        par_transpose_strided_uninit(
            sched,
            &src,
            cols,
            &mut mid,
            pad_stride,
            rows,
            cols,
            opts.clone(),
        )
        .unwrap();

        let mut mid2 = vec![MaybeUninit::<usize>::uninit(); rows * cols];
        // SAFETY: `mid` rows `0..cols` each have `0..rows` initialized above.
        unsafe {
            par_transpose_strided_uninit_to_uninit(
                sched,
                &mid,
                pad_stride,
                &mut mid2,
                cols,
                cols,
                rows,
                opts.clone(),
            )
            .unwrap();
        }

        let mut roundtrip = vec![0usize; rows * cols];
        // SAFETY: all `rows * cols` entries of `mid2` were initialized by the transpose above.
        unsafe {
            par_copy_from_uninit(sched, &mid2, &mut roundtrip, opts.clone()).unwrap();
        }
        assert_eq!(roundtrip, src);

        let mut direct_rt = vec![0usize; rows * cols];
        // SAFETY: `mid` rows `0..cols` each have `0..rows` initialized above.
        unsafe {
            par_transpose_strided_from_uninit(
                sched,
                &mid,
                pad_stride,
                &mut direct_rt,
                cols,
                cols,
                rows,
                opts.clone(),
            )
            .unwrap();
        }
        assert_eq!(direct_rt, src);

        // Verify strided uninit row FFT on padded complex rows (only prefix `0..n` initialized).
        let n = 7usize;
        let stride = 9usize;
        let num_rows = 4usize;
        let plan = FftPlan::<f64>::new(n).unwrap();
        let mut buf = vec![MaybeUninit::<Complex64>::uninit(); num_rows * stride];

        for r in 0..num_rows {
            for c in 0..n {
                buf[r * stride + c].write(Complex64::new((r * 10 + c) as f64, 0.0));
            }
        }

        // SAFETY: first `n` elements of each `stride`-spaced row were initialized above.
        unsafe {
            par_fft_strided_uninit_rows(
                sched,
                &plan,
                &mut buf,
                stride,
                Direction::Forward,
                Some(1.0 / (n as f64)),
                opts,
            )
            .unwrap();
        }

        for r in 0..num_rows {
            // SAFETY: `par_fft_strided_uninit_rows` leaves prefix `0..n` initialized.
            let dc = unsafe { buf[r * stride].assume_init() };
            let expected_dc = (0..n).map(|c| (r * 10 + c) as f64).sum::<f64>() / (n as f64);
            assert!((dc.re - expected_dc).abs() < 1e-12);
        }
    }
}
