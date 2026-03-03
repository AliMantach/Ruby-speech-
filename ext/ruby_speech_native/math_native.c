/* ============================================================================
 * math_native.c — Numerically stable math primitives
 * ============================================================================
 *
 * These functions form the numerical backbone of the ASR system:
 *   log_sum_exp  — used in every GMM scoring call
 *   mean_vector  — flat-start init and CMVN
 *   variance_vector — flat-start init and CMVN
 *
 * Optimizations:
 *   - Manual 4-wide loop unrolling to help compiler auto-vectorize
 *   - Single pass max-find then sum (avoids second pass through data)
 *   - Scalar inv_n multiply instead of per-element divide
 * ============================================================================ */

#include "math_native.h"
#include <math.h>
#include <float.h>
#include <string.h>

/* ---------------------------------------------------------------------------
 * log_sum_exp_c
 * log(sum(exp(values[i]))) computed stably via:
 *   max_val + log(sum(exp(values[i] - max_val)))
 * ---------------------------------------------------------------------------*/
double log_sum_exp_c(const double *values, int n) {
    if (n == 0) return -DBL_MAX;

    /* Find max — unrolled 4-wide */
    double max_val = values[0];
    int i = 1;
    for (; i + 3 < n; i += 4) {
        double a = values[i], b = values[i+1], c = values[i+2], d = values[i+3];
        double ab = a > b ? a : b;
        double cd = c > d ? c : d;
        double best = ab > cd ? ab : cd;
        if (best > max_val) max_val = best;
    }
    for (; i < n; i++) {
        if (values[i] > max_val) max_val = values[i];
    }

    if (max_val <= -DBL_MAX / 2.0) return -DBL_MAX;

    /* Sum exp(v - max) — unrolled 4-wide */
    double sum = 0.0;
    i = 0;
    for (; i + 3 < n; i += 4) {
        sum += exp(values[i]   - max_val)
             + exp(values[i+1] - max_val)
             + exp(values[i+2] - max_val)
             + exp(values[i+3] - max_val);
    }
    for (; i < n; i++) {
        sum += exp(values[i] - max_val);
    }

    return max_val + log(sum);
}

/* ---------------------------------------------------------------------------
 * mean_vector_c
 * ---------------------------------------------------------------------------*/
void mean_vector_c(const double *matrix, int n, int dim, double *out_mean) {
    memset(out_mean, 0, (size_t)dim * sizeof(double));

    for (int i = 0; i < n; i++) {
        const double *row = matrix + (size_t)i * dim;
        int d = 0;
        /* Unroll 4-wide */
        for (; d + 3 < dim; d += 4) {
            out_mean[d]   += row[d];
            out_mean[d+1] += row[d+1];
            out_mean[d+2] += row[d+2];
            out_mean[d+3] += row[d+3];
        }
        for (; d < dim; d++) {
            out_mean[d] += row[d];
        }
    }

    double inv_n = 1.0 / (double)n;
    for (int d = 0; d < dim; d++) {
        out_mean[d] *= inv_n;
    }
}

/* ---------------------------------------------------------------------------
 * variance_vector_c
 * ---------------------------------------------------------------------------*/
void variance_vector_c(const double *matrix, int n, int dim,
                        const double *mean, double *out_var) {
    memset(out_var, 0, (size_t)dim * sizeof(double));

    for (int i = 0; i < n; i++) {
        const double *row = matrix + (size_t)i * dim;
        int d = 0;
        for (; d + 3 < dim; d += 4) {
            double e0 = row[d]   - mean[d];
            double e1 = row[d+1] - mean[d+1];
            double e2 = row[d+2] - mean[d+2];
            double e3 = row[d+3] - mean[d+3];
            out_var[d]   += e0 * e0;
            out_var[d+1] += e1 * e1;
            out_var[d+2] += e2 * e2;
            out_var[d+3] += e3 * e3;
        }
        for (; d < dim; d++) {
            double e = row[d] - mean[d];
            out_var[d] += e * e;
        }
    }

    double inv_n = 1.0 / (double)n;
    for (int d = 0; d < dim; d++) {
        out_var[d] *= inv_n;
    }
}
