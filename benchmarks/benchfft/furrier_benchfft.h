/*
 * C ABI for integrating `furrier` into FFTW's `benchfft` harness or external C/C++ suites.
 *
 * Complex arrays are interleaved pairs `[re, im]` (identical to `fftw_complex` / `bench_complex`).
 * Real-to-complex (`FURRIER_KIND_R2C`) and complex-to-real (`FURRIER_KIND_C2R`) transforms are
 * out-of-place and use contiguous row-major `rows * (cols / 2 + 1)` Hermitian spectrum layout.
 * All transforms are unnormalized (matching FFTW and benchfft conventions).
 */
#ifndef FURRIER_BENCHFFT_H
#define FURRIER_BENCHFFT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FURRIER_KIND_C2C 0
#define FURRIER_KIND_R2C 1
#define FURRIER_KIND_C2R 2

typedef struct FurrierPlanF64 FurrierPlanF64;
typedef struct FurrierPlanF32 FurrierPlanF32;

const char *furrier_benchfft_version(void);

FurrierPlanF64 *furrier_plan_create_f64(int kind, int rank, size_t n0, size_t n1, int sign);
int furrier_plan_execute_f64(FurrierPlanF64 *plan, const double *in_ptr, double *out_ptr);
void furrier_plan_destroy_f64(FurrierPlanF64 *plan);

FurrierPlanF32 *furrier_plan_create_f32(int kind, int rank, size_t n0, size_t n1, int sign);
int furrier_plan_execute_f32(FurrierPlanF32 *plan, const float *in_ptr, float *out_ptr);
void furrier_plan_destroy_f32(FurrierPlanF32 *plan);

#ifdef __cplusplus
}
#endif

#endif /* FURRIER_BENCHFFT_H */
