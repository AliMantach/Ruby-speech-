#ifndef VITERBI_NATIVE_H
#define VITERBI_NATIVE_H

/* ============================================================================
 * viterbi_native.h — Embedded Viterbi alignment + EM accumulation
 *
 * HMM data flat-array encoding (passed from Ruby):
 * ─────────────────────────────────────────────────
 * hmm_flat[] encodes, for each phone in the utterance sequence:
 *   For each state s in [0..spp-1]:
 *     [0]        K  (double, cast to int) — num GMM components
 *     [1..K]     weights[K]              — log weights
 *     [K+1..2K]  log_normconsts[K]
 *     [2K+1..]   means[K*D]              — row-major: component k, then dim d
 *     [..]       inv_variances[K*D]
 *   After all spp states:
 *     log_transitions[(spp+1)*(spp+1)]   — row-major
 *
 * hmm_offsets[] — integer array, hmm_offsets[p] = byte offset (in doubles)
 *                 to the start of phone p's block in hmm_flat.
 * ============================================================================ */

#include <stddef.h>

/* ── Main Viterbi alignment ─────────────────────────────────────────────────
 *
 * features_flat[t*dim + d] = frame t, dimension d  (row-major)
 * hmm_flat / hmm_offsets   = HMM data as described above
 * out_phone_idx[t]         = which phone was active at frame t
 * out_state_idx[t]         = which state within that phone
 *
 * Returns log-likelihood of the best path, or -DBL_MAX on failure.
 * Caller must allocate out_phone_idx[num_frames] and out_state_idx[num_frames].
 * ────────────────────────────────────────────────────────────────────────── */
double embedded_viterbi_align_c(
    const double *features_flat,  /* [num_frames * dim]           */
    int           num_frames,
    int           dim,
    const double *hmm_flat,       /* packed HMM data              */
    const int    *hmm_offsets,    /* [num_phones] offsets into hmm_flat */
    int           num_phones,
    int           spp,            /* states per phone             */
    int          *out_phone_idx,  /* [num_frames] output          */
    int          *out_state_idx   /* [num_frames] output          */
);

/* ── EM statistic accumulation ──────────────────────────────────────────────
 *
 * After alignment, accumulate sufficient statistics for the M-step.
 *
 * Accumulator flat arrays (shared across utterances, updated atomically):
 *   acc_count   [global_state * K]         += γ_k(t)
 *   acc_mean_sum[global_state * K * D + k*D + d] += γ_k(t) * x_d
 *   acc_var_sum [global_state * K * D + k*D + d] += γ_k(t) * x_d²
 *
 * global_state = phone_id * spp + state_idx
 * phone_ids[p] = global phone index for phone p in this utterance's sequence
 * ────────────────────────────────────────────────────────────────────────── */
void accumulate_stats_c(
    const double *features_flat,  /* [num_frames * dim]           */
    int           num_frames,
    int           dim,
    const int    *phone_idx,      /* [num_frames] alignment       */
    const int    *state_idx,      /* [num_frames] alignment       */
    const int    *phone_ids,      /* [num_phones] global phone id */
    int           num_phones,
    int           spp,
    int           K,              /* GMM components (same for all states) */
    const double *gmm_weights,    /* [total_global_states * K]    */
    const double *gmm_log_nc,     /* [total_global_states * K]    */
    const double *gmm_means,      /* [total_global_states * K * D]*/
    const double *gmm_inv_vars,   /* [total_global_states * K * D]*/
    double       *acc_count,      /* [total_global_states * K]    */
    double       *acc_mean_sum,   /* [total_global_states * K * D]*/
    double       *acc_var_sum     /* [total_global_states * K * D]*/
);

#endif /* VITERBI_NATIVE_H */
