#![doc = include_str!("../README.md")]
#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

mod batch;
mod disjoint;
mod executor;
mod fft1d;
mod grid2d;
mod grid3d;
mod grid_nd;
mod nufft;
#[cfg(feature = "spectral")]
mod spectral;

use furrier_core::{FftError, MemStack, StackReq};

pub use cauldrun_scheduler::{
    CancelToken, Cancelled, Dispatch, DispatchOptions, HardwareArbiter, JobPriority, WorkScheduler,
};

pub use batch::{
    par_czt_batch, par_czt_batch_with, par_czt_batch_with_stack, par_czt_real_batch,
    par_czt_real_batch_with, par_czt_real_batch_with_stack, par_dct_batch, par_dct_batch_with,
    par_dct_batch_with_stack, par_dst_batch, par_dst_batch_with, par_dst_batch_with_stack,
    par_fft_batch, par_fft_batch_with, par_fft_batch_with_stack, par_ifft_normalized_batch,
    par_ifft_normalized_batch_with, par_ifft_normalized_batch_with_stack, par_irfft_batch,
    par_irfft_batch_with, par_irfft_batch_with_stack, par_rfft_batch, par_rfft_batch_with,
    par_rfft_batch_with_stack,
};
pub use executor::FftExecutor;
pub use fft1d::{
    par_fft_1d, par_fft_1d_scratch_req, par_fft_1d_with, par_fft_1d_with_stack,
    par_ifft_1d_normalized, par_ifft_1d_normalized_with, par_ifft_1d_normalized_with_stack,
};
pub use grid_nd::{
    par_fft_nd, par_fft_nd_scratch_req, par_fft_nd_with, par_fft_nd_with_stack,
    par_ifft_nd_normalized, par_ifft_nd_normalized_with, par_ifft_nd_normalized_with_stack,
    par_irfft_nd, par_irfft_nd_scratch_req, par_irfft_nd_with, par_irfft_nd_with_stack,
    par_rfft_nd, par_rfft_nd_scratch_req, par_rfft_nd_with, par_rfft_nd_with_stack,
};
pub use grid2d::{
    par_dct_2d, par_dct_2d_in_place, par_dct_2d_in_place_with, par_dct_2d_in_place_with_stack,
    par_dct_2d_scratch_req, par_dct_2d_with, par_dct_2d_with_stack, par_dst_2d,
    par_dst_2d_in_place, par_dst_2d_in_place_with, par_dst_2d_in_place_with_stack,
    par_dst_2d_scratch_req, par_dst_2d_with, par_dst_2d_with_stack, par_fft_2d,
    par_fft_2d_scratch_req, par_fft_2d_with, par_fft_2d_with_stack, par_ifft_2d_normalized,
    par_ifft_2d_normalized_with, par_ifft_2d_normalized_with_stack, par_irfft_2d,
    par_irfft_2d_scratch_req, par_irfft_2d_with, par_irfft_2d_with_stack, par_rfft_2d,
    par_rfft_2d_scratch_req, par_rfft_2d_with, par_rfft_2d_with_stack,
};
pub use grid3d::{
    par_fft_3d, par_fft_3d_scratch_req, par_fft_3d_with, par_fft_3d_with_stack,
    par_ifft_3d_normalized, par_ifft_3d_normalized_with, par_ifft_3d_normalized_with_stack,
    par_irfft_3d, par_irfft_3d_scratch_req, par_irfft_3d_with, par_irfft_3d_with_stack,
    par_rfft_3d, par_rfft_3d_scratch_req, par_rfft_3d_with, par_rfft_3d_with_stack,
};
pub use nufft::{
    par_nufft_1d_type1, par_nufft_1d_type1_with, par_nufft_1d_type2, par_nufft_1d_type2_with,
    par_nufft_2d_type1, par_nufft_2d_type1_with, par_nufft_2d_type2, par_nufft_2d_type2_with,
    par_nufft_3d_type1, par_nufft_3d_type1_with, par_nufft_3d_type2, par_nufft_3d_type2_with,
};
#[cfg(feature = "spectral")]
pub use spectral::{
    par_apft_freq_to_time_batch, par_apft_time_to_freq_batch, par_coherence, par_convolve_fft_2d,
    par_csd, par_frf, par_out_of_core_welch, par_stft, par_tfestimate, par_torus_fft_batch,
    par_torus_fft_batch_with, par_torus_fft_batch_with_stack, par_torus_ifft_batch,
    par_torus_ifft_batch_with, par_torus_ifft_batch_with_stack, par_torus_nd_fft_batch,
    par_torus_nd_fft_batch_with, par_torus_nd_fft_batch_with_stack, par_torus_nd_ifft_batch,
    par_torus_nd_ifft_batch_with, par_torus_nd_ifft_batch_with_stack, par_welch,
};

/// Minimum single 1D FFT length to execute via multi-threaded Bailey 4-step / Bluestein.
pub(crate) const PAR_1D_SINGLE_THRESHOLD: usize = 65_536;

/// Minimum 1D batch element count (`batch * n`) to dispatch across worker threads.
pub(crate) const PAR_1D_SERIAL_THRESHOLD: usize = 2048;

/// Minimum 2D/3D grid element count to dispatch across worker threads.
/// Smaller grids execute serially with zero thread wake-up overhead.
pub(crate) const PAR_2D_SERIAL_THRESHOLD: usize = 16_384;

#[inline]
pub(crate) fn check_cancelled(opts: &DispatchOptions) -> Result<(), ParallelFftError> {
    if opts.cancel.is_cancelled() || cauldrun_scheduler::is_ambient_cancelled() {
        Err(ParallelFftError::Cancelled(Cancelled))
    } else {
        Ok(())
    }
}

#[inline]
pub(crate) fn check_stack(stack: &MemStack, req: StackReq) -> Result<(), ParallelFftError> {
    if stack.can_hold(req) {
        Ok(())
    } else {
        let padding = stack.as_ptr().align_offset(req.align_bytes());

        Err(FftError::ScratchTooSmall {
            required_bytes: req.size_bytes().saturating_add(padding),
            available_bytes: stack.len_bytes(),
        }
        .into())
    }
}

/// Errors produced by parallel scheduled transforms.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParallelFftError {
    /// Underlying FFT plan or length error.
    #[error(transparent)]
    Fft(#[from] FftError),

    /// Spectral parameter or calculation error.
    #[cfg(feature = "spectral")]
    #[error(transparent)]
    Spectral(#[from] furrier_spectral::SpectralError),

    /// The parallel job was cancelled via [`CancelToken`].
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}
