#ifndef MATH_NATIVE_H
#define MATH_NATIVE_H

/* ============================================================================
 * math_native.h — Shared math primitives for GMM, Viterbi, MFCC
 * ============================================================================ */

#include <stddef.h>

/* Numerically stable log(sum(exp(values[0..n-1])))
 * Uses the max-subtraction trick to prevent underflow/overflow. */
double log_sum_exp_c(const double *values, int n);

/* Element-wise mean of n row-vectors each of length dim.
 * matrix is row-major: matrix[i*dim + d] = row i, dimension d.
 * Result written to out_mean[dim]. */
void mean_vector_c(const double *matrix, int n, int dim, double *out_mean);

/* Element-wise variance given pre-computed mean.
 * Result written to out_var[dim]. */
void variance_vector_c(const double *matrix, int n, int dim,
                        const double *mean, double *out_var);

/* Clamp x to [lo, hi] */
static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

#endif /* MATH_NATIVE_H */
