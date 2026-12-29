//! AMD HIP GPU 1D, 2D, and 3D Non-Uniform Fast Fourier Transform plans
//! ([`HipNufftPlan1D`], [`HipNufftPlan2D`], [`HipNufftPlan3D`]) supporting Type-1
//! (non-uniform -> uniform) and Type-2 (uniform -> non-uniform) transforms using
//! Barnett–Magland–af Klinteberg exponential-of-semicircle (ES) GPU spreading and
//! interpolation kernels, VRAM-resident execution, and [`crate::HipCapturedPlan`] (`HipGraphExec`).
#![deny(unsafe_op_in_unsafe_fn)]

mod plan1d;
mod plan2d;
mod plan3d;
mod type3;

pub use plan1d::HipNufftPlan1D;
pub use plan2d::HipNufftPlan2D;
pub use plan3d::HipNufftPlan3D;
pub use type3::{
    hip_nufft1d3, hip_nufft1d3_with_precision, hip_nufft2d3, hip_nufft2d3_with_precision,
    hip_nufft3d3, hip_nufft3d3_with_precision,
};

use cauldrun_hip::HipBuffer;

use crate::kernels::GpuPrecision;

#[derive(Clone, Copy)]
pub(super) struct NufftBuf<'a> {
    pub(super) buf: &'a HipBuffer,
    pub(super) off: usize,
}

impl<'a> NufftBuf<'a> {
    #[inline]
    pub(super) fn at(buf: &'a HipBuffer, off: usize) -> Self {
        Self { buf, off }
    }

    #[inline]
    pub(super) fn zero(buf: &'a HipBuffer) -> Self {
        Self { buf, off: 0 }
    }
}

/// Compute `(width, beta)` for the ES kernel $\psi(z) = \exp(\beta(\sqrt{1 - z^2} - 1))$
/// at oversampling ratio $\sigma = 2$.
pub(super) fn es_kernel_params(prec: GpuPrecision) -> (usize, f64) {
    let width = match prec {
        GpuPrecision::Fp32 => 8,
        GpuPrecision::DoubleSingle | GpuPrecision::Fp64 => 14,
    };
    let beta = 2.30 * (width as f64);

    (width, beta)
}

/// Evaluate exact Fourier transform $\hat{\psi}(\omega)$ of the continuous ES kernel at angular
/// frequency `angle` ($\omega \in [-\pi, \pi]$) via the $z = \sin\theta$ spectral midpoint
/// quadrature (`< 1e-15` error in `f64`).
pub(super) fn es_hat_phi_angle(angle: f64, width: usize, beta: f64) -> f64 {
    const N_QUAD: usize = 128;

    let a = 0.5 * (width as f64) * angle;
    let h = std::f64::consts::FRAC_PI_2 / (N_QUAD as f64);
    let mut sum = 0.0_f64;

    for i in 0..N_QUAD {
        let theta = ((i as f64) + 0.5) * h;
        let (st, ct) = theta.sin_cos();
        let w = (beta * (ct - 1.0)).exp();
        sum += w * (a * st).cos() * ct;
    }

    (width as f64) * h * sum
}

fn es_hat_phi(k: i64, n_grid: usize, width: usize, beta: f64) -> f64 {
    let angle = std::f64::consts::TAU * (k as f64) / (n_grid as f64);
    es_hat_phi_angle(angle, width, beta)
}

pub(super) fn build_inv_phi_table(
    n_modes: usize,
    n_grid: usize,
    width: usize,
    beta: f64,
) -> Vec<f64> {
    let half_m = (n_modes / 2) as i64;

    (0..n_modes)
        .map(|idx| {
            let k = (idx as i64) - half_m;
            1.0 / es_hat_phi(k, n_grid, width, beta)
        })
        .collect()
}
