/* ============================================================================
 * gmm_native.c — High-performance Gaussian Mixture Model scoring
 * ============================================================================
 *
 * Key optimizations:
 *   1. log_gaussian_k: 4-wide manual unroll of the D=39 inner loop
 *      → helps compiler emit AVX2 SIMD (4 doubles per cycle)
 *   2. Pre-computed log_normconsts and inv_variances (done once in Ruby)
 *      → inner loop is pure multiply-add, no log/sqrt calls
 *   3. Stack-allocated scores[] buffer (K ≤ 32)
 *      → no heap allocation in the hot path
 *   4. Batch function uses OpenMP to parallelize over frames
 *      → for pre-scoring all frames of an utterance before Viterbi
 * ============================================================================ */

#include "gmm_native.h"
#include "math_native.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_OPENMP
#  include <omp.h>
#endif

/* ---------------------------------------------------------------------------
 * log_gaussian_k — log probability of x under Gaussian component k
 *
 * log N(x|μ_k,σ²_k) = log_normconst_k - 0.5 * Σ_d (x_d - μ_{k,d})² / σ²_{k,d}
 *
 * Since inv_variances[k,d] = 1/σ²_{k,d} is pre-computed, the inner loop
 * is: diff = x[d] - mean; log_exp += diff*diff*inv_var;
 * This is a pure FMA chain with no division — ideal for SIMD.
 * ---------------------------------------------------------------------------*/
static inline double log_gaussian_k(
    int D,
    const double *means_k,       /* means for component k:      [D] */
    const double *inv_variances_k,/* 1/σ² for component k:       [D] */
    double log_normconst_k,
    const double *x
) {
    double log_exp = 0.0;
    int d = 0;

    /* 4-wide unroll — let compiler vectorize with AVX2 */
    for (; d + 3 < D; d += 4) {
        double d0 = x[d]   - means_k[d];
        double d1 = x[d+1] - means_k[d+1];
        double d2 = x[d+2] - means_k[d+2];
        double d3 = x[d+3] - means_k[d+3];
        log_exp += d0 * d0 * inv_variances_k[d]
                 + d1 * d1 * inv_variances_k[d+1]
                 + d2 * d2 * inv_variances_k[d+2]
                 + d3 * d3 * inv_variances_k[d+3];
    }
    /* Scalar remainder */
    for (; d < D; d++) {
        double diff = x[d] - means_k[d];
        log_exp += diff * diff * inv_variances_k[d];
    }

    return log_normconst_k - 0.5 * log_exp;
}

/* ---------------------------------------------------------------------------
 * gmm_log_likelihood_c
 * ---------------------------------------------------------------------------*/
double gmm_log_likelihood_c(
    int K, int D,
    const double *weights,
    const double *log_normconsts,
    const double *means,
    const double *inv_variances,
    const double *x
) {
    /* Stack buffer — K is small (1/2/4/8/16/32) */
    double scores[64];

    for (int k = 0; k < K; k++) {
        scores[k] = weights[k] + log_gaussian_k(
            D,
            means + (size_t)k * D,
            inv_variances + (size_t)k * D,
            log_normconsts[k],
            x
        );
    }

    return log_sum_exp_c(scores, K);
}

/* ---------------------------------------------------------------------------
 * gmm_log_responsibilities_c
 * ---------------------------------------------------------------------------*/
void gmm_log_responsibilities_c(
    int K, int D,
    const double *weights,
    const double *log_normconsts,
    const double *means,
    const double *inv_variances,
    const double *x,
    double *log_resp
) {
    for (int k = 0; k < K; k++) {
        log_resp[k] = weights[k] + log_gaussian_k(
            D,
            means + (size_t)k * D,
            inv_variances + (size_t)k * D,
            log_normconsts[k],
            x
        );
    }

    double total = log_sum_exp_c(log_resp, K);
    for (int k = 0; k < K; k++) {
        log_resp[k] -= total;
    }
}

/* ---------------------------------------------------------------------------
 * gmm_log_likelihood_batch_c
 *
 * Pre-score all frames against one GMM state before running Viterbi.
 * OpenMP parallelizes over frames — each frame is independent.
 * ---------------------------------------------------------------------------*/
void gmm_log_likelihood_batch_c(
    int K, int D, int num_frames,
    const double *weights,
    const double *log_normconsts,
    const double *means,
    const double *inv_variances,
    const double *features,
    double *out_ll
) {
#ifdef HAVE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int t = 0; t < num_frames; t++) {
        out_ll[t] = gmm_log_likelihood_c(
            K, D,
            weights, log_normconsts, means, inv_variances,
            features + (size_t)t * D
        );
    }
}
