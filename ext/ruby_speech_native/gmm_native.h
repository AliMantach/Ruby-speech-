#ifndef GMM_NATIVE_H
#define GMM_NATIVE_H

/* ============================================================================
 * gmm_native.h — Diagonal-covariance Gaussian Mixture Model scoring
 *
 * This is THE hottest code in the entire ASR system.
 * Called for every (frame, HMM-state) pair during Viterbi alignment:
 *   num_utterances × num_frames × num_phones × spp × K × D operations
 *
 * Memory layout (all arrays are row-major, K components × D dimensions):
 *   weights[k]           — log weight of Gaussian component k
 *   log_normconsts[k]    — precomputed: -0.5*(D*log(2π) + Σ log(σ²_d))
 *   means[k*D + d]       — mean of component k, dimension d
 *   inv_variances[k*D+d] — 1/σ²_d for component k, dimension d
 * ============================================================================ */

#include <stddef.h>

/* Compute log P(x | GMM) = log_sum_exp over K Gaussians.
 * x[D] is the feature vector (e.g. 39-dim MFCC).
 * All arrays must be contiguous C doubles. */
double gmm_log_likelihood_c(
    int K, int D,
    const double *weights,
    const double *log_normconsts,
    const double *means,        /* [K*D] */
    const double *inv_variances, /* [K*D] */
    const double *x             /* [D]   */
);

/* Compute per-component log-responsibilities (E-step soft assignments).
 * log_resp[k] = log w_k + log N(x|μ_k,σ_k) - log P(x|GMM)
 * Output written to log_resp[K]. */
void gmm_log_responsibilities_c(
    int K, int D,
    const double *weights,
    const double *log_normconsts,
    const double *means,
    const double *inv_variances,
    const double *x,
    double *log_resp   /* output [K] */
);

/* Batch version: compute log-likelihood for num_frames feature vectors.
 * features[t*D + d] = frame t, dimension d.
 * out_ll[t] = log P(features[t] | GMM). */
void gmm_log_likelihood_batch_c(
    int K, int D, int num_frames,
    const double *weights,
    const double *log_normconsts,
    const double *means,
    const double *inv_variances,
    const double *features,   /* [num_frames*D] */
    double *out_ll            /* [num_frames]   */
);

#endif /* GMM_NATIVE_H */
