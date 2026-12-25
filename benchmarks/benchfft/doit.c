/*
 * Drop-in FFTW `benchfft` benchee adapter for `furrier`.
 *
 * Copy `benchees/furrier/doit.c` and `furrier_benchfft.h` into a checkout of
 * https://github.com/FFTW/benchfft and link against `libfurrier_benchfft.a`.
 */
#include "bench-user.h"
#include "furrier_benchfft.h"
#include <stdio.h>

#if defined(BENCHFFT_SINGLE)
typedef FurrierPlanF32 furrier_plan_t;
#define FURRIER_CREATE  furrier_plan_create_f32
#define FURRIER_EXEC    furrier_plan_execute_f32
#define FURRIER_DESTROY furrier_plan_destroy_f32
#else
typedef FurrierPlanF64 furrier_plan_t;
#define FURRIER_CREATE  furrier_plan_create_f64
#define FURRIER_EXEC    furrier_plan_execute_f64
#define FURRIER_DESTROY furrier_plan_destroy_f64
#endif

static const char *mkversion(void) { return furrier_benchfft_version(); }

BEGIN_BENCH_DOC
BENCH_DOC("name", "furrier")
BENCH_DOCF("version", mkversion)
BENCH_DOC("package", "furrier")
BENCH_DOC("language", "Rust")
BENCH_DOC("url", "https://github.com/witchcraft-eda/furrier")
BENCH_DOC("notes", "Pure-Rust mixed-radix Stockham + 4-step + Bluestein FFT with NEON/AVX2 SIMD kernels and dyn-stack zero-alloc execution.")
END_BENCH_DOC

static furrier_plan_t *the_plan = NULL;

int can_do(struct problem *p)
{
    if (LDOUBLE_PRECISION) return 0;
    if (p->split) return 0;
    if (p->vrank != 0) return 0;
    if (p->rank != 1 && p->rank != 2) return 0;
    if (p->kind == PROBLEM_REAL && problem_in_place(p)) return 0;
    return 1;
}

void copy_h2c(struct problem *p, bench_complex *out)
{
    copy_h2c_unpacked(p, out, -1.0);
}

void copy_c2h(struct problem *p, bench_complex *in)
{
    copy_c2h_unpacked(p, in, -1.0);
}

void copy_r2c(struct problem *p, bench_complex *out)
{
    copy_r2c_packed(p, out);
}

void copy_c2r(struct problem *p, bench_complex *in)
{
    copy_c2r_packed(p, in);
}

void setup(struct problem *p)
{
    int kind;
    size_t n0, n1;

    BENCH_ASSERT(can_do(p));
    n0 = (size_t)p->n[0];
    n1 = (p->rank == 2) ? (size_t)p->n[1] : 1;

    if (p->kind == PROBLEM_COMPLEX) {
        kind = FURRIER_KIND_C2C;
    } else if (p->sign == -1) {
        kind = FURRIER_KIND_R2C;
    } else {
        kind = FURRIER_KIND_C2R;
    }

    the_plan = FURRIER_CREATE(kind, (int)p->rank, n0, n1, p->sign);
    BENCH_ASSERT(the_plan != NULL);
}

void doit(int iter, struct problem *p)
{
    int i;
    const bench_real *in_ptr = (const bench_real *)p->in;
    bench_real *out_ptr = (bench_real *)p->out;
    furrier_plan_t *plan = the_plan;

    for (i = 0; i < iter; ++i) {
        int rc = FURRIER_EXEC(plan, in_ptr, out_ptr);
        BENCH_ASSERT(rc == 0);
    }
}

void done(struct problem *p)
{
    UNUSED(p);
    if (the_plan != NULL) {
        FURRIER_DESTROY(the_plan);
        the_plan = NULL;
    }
}
