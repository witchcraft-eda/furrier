/*
 * Standalone C smoke test verifying `libfurrier_benchfft.a` across 1D/2D C2C and R2C/C2R
 * in both f64 and f32, including out-of-place and in-place execution.
 */
#include "furrier_benchfft.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void check(int cond, const char *msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

int main(void) {
    printf("furrier_benchfft_version = %s\n", furrier_benchfft_version());

    /* 1. 1D C2C f64 in-place round-trip (N = 127 prime) */
    {
        const size_t n = 127;
        double *buf = (double *)calloc(2 * n, sizeof(double));
        double *orig = (double *)calloc(2 * n, sizeof(double));
        for (size_t i = 0; i < n; ++i) {
            orig[2 * i] = sin(0.13 * (double)i);
            orig[2 * i + 1] = cos(0.07 * (double)i);
            buf[2 * i] = orig[2 * i];
            buf[2 * i + 1] = orig[2 * i + 1];
        }
        FurrierPlanF64 *fwd = furrier_plan_create_f64(FURRIER_KIND_C2C, 1, n, 1, -1);
        FurrierPlanF64 *inv = furrier_plan_create_f64(FURRIER_KIND_C2C, 1, n, 1, +1);
        check(fwd != NULL && inv != NULL, "create 1D C2C f64 plans");
        check(furrier_plan_execute_f64(fwd, buf, buf) == 0, "exec 1D C2C fwd");
        check(furrier_plan_execute_f64(inv, buf, buf) == 0, "exec 1D C2C inv");
        for (size_t i = 0; i < 2 * n; ++i) {
            double err = fabs(buf[i] / (double)n - orig[i]);
            check(err < 1e-12, "1D C2C f64 round-trip accuracy");
        }
        furrier_plan_destroy_f64(fwd);
        furrier_plan_destroy_f64(inv);
        free(buf);
        free(orig);
    }

    /* 2. 2D C2C f64 out-of-place round-trip (16x24) */
    {
        const size_t rows = 16, cols = 24, total = rows * cols;
        double *inp = (double *)calloc(2 * total, sizeof(double));
        double *mid = (double *)calloc(2 * total, sizeof(double));
        double *out = (double *)calloc(2 * total, sizeof(double));
        for (size_t i = 0; i < total; ++i) {
            inp[2 * i] = cos(0.21 * (double)i);
            inp[2 * i + 1] = sin(0.17 * (double)i);
        }
        FurrierPlanF64 *fwd = furrier_plan_create_f64(FURRIER_KIND_C2C, 2, rows, cols, -1);
        FurrierPlanF64 *inv = furrier_plan_create_f64(FURRIER_KIND_C2C, 2, rows, cols, +1);
        check(fwd != NULL && inv != NULL, "create 2D C2C f64 plans");
        check(furrier_plan_execute_f64(fwd, inp, mid) == 0, "exec 2D C2C fwd");
        check(furrier_plan_execute_f64(inv, mid, out) == 0, "exec 2D C2C inv");
        for (size_t i = 0; i < 2 * total; ++i) {
            double err = fabs(out[i] / (double)total - inp[i]);
            check(err < 1e-12, "2D C2C f64 round-trip accuracy");
        }
        furrier_plan_destroy_f64(fwd);
        furrier_plan_destroy_f64(inv);
        free(inp);
        free(mid);
        free(out);
    }

    /* 3. 1D R2C / C2R f64 round-trip (N = 256) */
    {
        const size_t n = 256, spec = n / 2 + 1;
        double *inp = (double *)calloc(n, sizeof(double));
        double *freq = (double *)calloc(2 * spec, sizeof(double));
        double *back = (double *)calloc(n, sizeof(double));
        for (size_t i = 0; i < n; ++i) inp[i] = sin(0.31 * (double)i) + 0.25 * cos(0.73 * (double)i);
        FurrierPlanF64 *r2c = furrier_plan_create_f64(FURRIER_KIND_R2C, 1, n, 1, -1);
        FurrierPlanF64 *c2r = furrier_plan_create_f64(FURRIER_KIND_C2R, 1, n, 1, +1);
        check(r2c != NULL && c2r != NULL, "create 1D R2C/C2R f64 plans");
        check(furrier_plan_execute_f64(r2c, inp, freq) == 0, "exec 1D R2C");
        check(furrier_plan_execute_f64(c2r, freq, back) == 0, "exec 1D C2R");
        for (size_t i = 0; i < n; ++i) {
            check(fabs(back[i] / (double)n - inp[i]) < 1e-12, "1D R2C/C2R f64 round-trip");
        }
        furrier_plan_destroy_f64(r2c);
        furrier_plan_destroy_f64(c2r);
        free(inp);
        free(freq);
        free(back);
    }

    /* 4. 2D R2C / C2R f32 round-trip (32x18) */
    {
        const size_t rows = 32, cols = 18, spec_cols = cols / 2 + 1;
        float *inp = (float *)calloc(rows * cols, sizeof(float));
        float *freq = (float *)calloc(2 * rows * spec_cols, sizeof(float));
        float *back = (float *)calloc(rows * cols, sizeof(float));
        for (size_t i = 0; i < rows * cols; ++i) inp[i] = (float)sin(0.19 * (double)i);
        FurrierPlanF32 *r2c = furrier_plan_create_f32(FURRIER_KIND_R2C, 2, rows, cols, -1);
        FurrierPlanF32 *c2r = furrier_plan_create_f32(FURRIER_KIND_C2R, 2, rows, cols, +1);
        check(r2c != NULL && c2r != NULL, "create 2D R2C/C2R f32 plans");
        check(furrier_plan_execute_f32(r2c, inp, freq) == 0, "exec 2D R2C f32");
        check(furrier_plan_execute_f32(c2r, freq, back) == 0, "exec 2D C2R f32");
        for (size_t i = 0; i < rows * cols; ++i) {
            check(fabsf(back[i] / (float)(rows * cols) - inp[i]) < 1e-4f, "2D R2C/C2R f32 round-trip");
        }
        furrier_plan_destroy_f32(r2c);
        furrier_plan_destroy_f32(c2r);
        free(inp);
        free(freq);
        free(back);
    }

    printf("ALL benchfft C-ABI smoke tests PASSED.\n");
    return 0;
}
