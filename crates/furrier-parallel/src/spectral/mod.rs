mod apft;
mod conv;
mod cross;
mod stft;
mod torus;
mod welch;

pub use apft::{par_apft_freq_to_time_batch, par_apft_time_to_freq_batch};
pub use conv::par_convolve_fft_2d;
pub use cross::{par_coherence, par_csd, par_frf, par_tfestimate};
pub use stft::par_stft;
pub use torus::{
    par_torus_fft_batch, par_torus_fft_batch_with, par_torus_fft_batch_with_stack,
    par_torus_ifft_batch, par_torus_ifft_batch_with, par_torus_ifft_batch_with_stack,
    par_torus_nd_fft_batch, par_torus_nd_fft_batch_with, par_torus_nd_fft_batch_with_stack,
    par_torus_nd_ifft_batch, par_torus_nd_ifft_batch_with, par_torus_nd_ifft_batch_with_stack,
};
pub use welch::{par_out_of_core_welch, par_welch};

/// Minimum total FFT elements (`segments * nfft` or `frames * nfft`) before spawning
/// multi-threaded spectral work. Smaller workloads stay on the calling thread.
const PAR_SPECTRAL_WORK_THRESHOLD: usize = 16_384;
