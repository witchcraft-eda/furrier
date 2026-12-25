#include <complex>
#include <cstddef>
#include "pocketfft_hdronly.h"

extern "C" {

void pfft_c2c_1d_f64(size_t n, const double *in_ptr, double *out_ptr, int forward, size_t nthreads) {
    pocketfft::shape_t shape{n};
    pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
    pocketfft::shape_t axes{0};
    pocketfft::c2c<double>(
        shape,
        stride,
        stride,
        axes,
        forward != 0,
        reinterpret_cast<const std::complex<double> *>(in_ptr),
        reinterpret_cast<std::complex<double> *>(out_ptr),
        1.0,
        nthreads);
}

void pfft_c2c_1d_f32(size_t n, const float *in_ptr, float *out_ptr, int forward, size_t nthreads) {
    pocketfft::shape_t shape{n};
    pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(sizeof(std::complex<float>))};
    pocketfft::shape_t axes{0};
    pocketfft::c2c<float>(
        shape,
        stride,
        stride,
        axes,
        forward != 0,
        reinterpret_cast<const std::complex<float> *>(in_ptr),
        reinterpret_cast<std::complex<float> *>(out_ptr),
        1.0f,
        nthreads);
}

void pfft_r2c_1d_f64(size_t n, const double *in_ptr, double *out_ptr, size_t nthreads) {
    pocketfft::shape_t shape{n};
    pocketfft::stride_t stride_in{static_cast<std::ptrdiff_t>(sizeof(double))};
    pocketfft::stride_t stride_out{static_cast<std::ptrdiff_t>(sizeof(std::complex<double>))};
    pocketfft::r2c<double>(
        shape,
        stride_in,
        stride_out,
        static_cast<size_t>(0),
        true,
        in_ptr,
        reinterpret_cast<std::complex<double> *>(out_ptr),
        1.0,
        nthreads);
}

void pfft_c2c_2d_f64(
    size_t rows,
    size_t cols,
    const double *in_ptr,
    double *out_ptr,
    int forward,
    size_t nthreads) {
    pocketfft::shape_t shape{rows, cols};
    const std::ptrdiff_t elem = static_cast<std::ptrdiff_t>(sizeof(std::complex<double>));
    pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(cols) * elem, elem};
    pocketfft::shape_t axes{0, 1};
    pocketfft::c2c<double>(
        shape,
        stride,
        stride,
        axes,
        forward != 0,
        reinterpret_cast<const std::complex<double> *>(in_ptr),
        reinterpret_cast<std::complex<double> *>(out_ptr),
        1.0,
        nthreads);
}

void pfft_c2c_batch_f64(
    size_t batch,
    size_t n,
    const double *in_ptr,
    double *out_ptr,
    int forward,
    size_t nthreads) {
    pocketfft::shape_t shape{batch, n};
    const std::ptrdiff_t elem = static_cast<std::ptrdiff_t>(sizeof(std::complex<double>));
    pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(n) * elem, elem};
    pocketfft::shape_t axes{1};
    pocketfft::c2c<double>(
        shape,
        stride,
        stride,
        axes,
        forward != 0,
        reinterpret_cast<const std::complex<double> *>(in_ptr),
        reinterpret_cast<std::complex<double> *>(out_ptr),
        1.0,
        nthreads);
}

void pfft_c2c_batch_f32(
    size_t batch,
    size_t n,
    const float *in_ptr,
    float *out_ptr,
    int forward,
    size_t nthreads) {
    pocketfft::shape_t shape{batch, n};
    const std::ptrdiff_t elem = static_cast<std::ptrdiff_t>(sizeof(std::complex<float>));
    pocketfft::stride_t stride{static_cast<std::ptrdiff_t>(n) * elem, elem};
    pocketfft::shape_t axes{1};
    pocketfft::c2c<float>(
        shape,
        stride,
        stride,
        axes,
        forward != 0,
        reinterpret_cast<const std::complex<float> *>(in_ptr),
        reinterpret_cast<std::complex<float> *>(out_ptr),
        1.0f,
        nthreads);
}

} // extern "C"
