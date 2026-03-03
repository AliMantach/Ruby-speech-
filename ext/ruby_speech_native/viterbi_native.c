/* ============================================================================
 * viterbi_native.c — Embedded Viterbi alignment + EM stat accumulation
 * ============================================================================
 *
 * Key optimizations vs the Ruby implementation:
 *
 *  1. No Ruby GC pressure — all working memory is malloc'd in C.
 *  2. Flat 1-D arrays for trellis: viterbi[t*S + j] instead of nested arrays.
 *  3. Pre-scored emission table: all (frame, state) GMM scores computed first,
 *     then the trellis fill is pure addition (no function calls in inner loop).
 *  4. Emission pre-scoring uses OpenMP to parallelize over composite states.
 *  5. Back-pointer uses int32 (4 bytes) instead of Ruby Fixnum (word-sized).
 *  6. accumulate_stats uses soft assignment (responsibilities) without
 *     allocating per-frame arrays — computed and consumed immediately.
 *
 * Memory allocation strategy:
 *   - Trellis rows (viterbi, backptr): two alternating 1-D arrays of size S,
 *     avoiding allocation of a full (T × S) matrix for large utterances.
 *   - Pre-scored emissions: full (T × S) table — enables SIMD-friendly access.
 * ============================================================================ */

#include "viterbi_native.h"
#include "gmm_native.h"
#include "math_native.h"

#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_OPENMP
#  include <omp.h>
#endif

/* ── Internal helpers ──────────────────────────────────────────────────────── */

/* Parse GMM block starting at hmm_flat[offset] for state s.
 * Returns the number of doubles consumed. */
static int parse_gmm_block(
    const double *hmm_flat, int offset, int D,
    int *out_K,
    const double **out_weights,
    const double **out_log_nc,
    const double **out_means,
    const double **out_inv_var
) {
    int K = (int)hmm_flat[offset];
    *out_K       = K;
    *out_weights = hmm_flat + offset + 1;
    *out_log_nc  = hmm_flat + offset + 1 + K;
    *out_means   = hmm_flat + offset + 1 + 2*K;
    *out_inv_var = hmm_flat + offset + 1 + 2*K + (size_t)K * D;
    return 1 + 2*K + 2*(int)((size_t)K * D);
}

/* ── embedded_viterbi_align_c ─────────────────────────────────────────────── */
double embedded_viterbi_align_c(
    const double *features_flat,
    int           num_frames,
    int           dim,
    const double *hmm_flat,
    const int    *hmm_offsets,
    int           num_phones,
    int           spp,
    int          *out_phone_idx,
    int          *out_state_idx
) {
    const double NEG_INF = -DBL_MAX;
    int total_states = num_phones * spp;

    if (num_frames < num_phones || total_states == 0) return NEG_INF;

    /* ── Step 1: Build composite state arrays ──────────────────────────────
     * For composite state j:
     *   cs_phone[j]  = which phone
     *   cs_state[j]  = which state within phone
     *   cs_offset[j] = offset in hmm_flat to this state's GMM block
     *   cs_K[j]      = num GMM components
     *   cs_weights/log_nc/means/inv_var → pointers into hmm_flat
     * ─────────────────────────────────────────────────────────────────── */
    int    *cs_phone  = (int    *)malloc((size_t)total_states * sizeof(int));
    int    *cs_state  = (int    *)malloc((size_t)total_states * sizeof(int));
    int    *cs_K      = (int    *)malloc((size_t)total_states * sizeof(int));
    const double **cs_w  = (const double **)malloc((size_t)total_states * sizeof(double*));
    const double **cs_nc = (const double **)malloc((size_t)total_states * sizeof(double*));
    const double **cs_m  = (const double **)malloc((size_t)total_states * sizeof(double*));
    const double **cs_iv = (const double **)malloc((size_t)total_states * sizeof(double*));
    /* Transition log-probs for composite state j:
     *   self_trans[j] = log P(j → j)
     *   fwd_trans[j]  = log P(prev_j → j)  (or NEG_INF if none)
     *   fwd_from[j]   = index of the predecessor composite state */
    double *self_trans = (double *)malloc((size_t)total_states * sizeof(double));
    double *fwd_trans  = (double *)malloc((size_t)total_states * sizeof(double));
    int    *fwd_from   = (int    *)malloc((size_t)total_states * sizeof(int));

    if (!cs_phone || !cs_state || !cs_K || !cs_w || !cs_nc ||
        !cs_m || !cs_iv || !self_trans || !fwd_trans || !fwd_from) {
        /* Allocation failure */
        free(cs_phone); free(cs_state); free(cs_K);
        free(cs_w); free(cs_nc); free(cs_m); free(cs_iv);
        free(self_trans); free(fwd_trans); free(fwd_from);
        return NEG_INF;
    }

    /* Fill composite state arrays by parsing hmm_flat */
    {
        int j = 0;
        for (int p = 0; p < num_phones; p++) {
            int cursor = hmm_offsets[p];
            for (int s = 0; s < spp; s++, j++) {
                cs_phone[j] = p;
                cs_state[j] = s;
                int K_s;
                const double *w_s, *nc_s, *m_s, *iv_s;
                int consumed = parse_gmm_block(
                    hmm_flat, cursor, dim,
                    &K_s, &w_s, &nc_s, &m_s, &iv_s
                );
                cs_K[j]  = K_s;
                cs_w[j]  = w_s;
                cs_nc[j] = nc_s;
                cs_m[j]  = m_s;
                cs_iv[j] = iv_s;
                cursor += consumed;
            }
            /* Transition matrix follows GMM blocks: (spp+1)^2 entries */
            int trans_sz = (spp + 1) * (spp + 1);
            const double *log_trans = hmm_flat + cursor;
            cursor += trans_sz;

            /* Fill self_trans and fwd_trans for this phone's states */
            for (int s = 0; s < spp; s++) {
                int jj = p * spp + s;
                /* Self-loop: trans[s][s] */
                self_trans[jj] = log_trans[(size_t)s * (spp + 1) + s];
                /* Forward: trans[s-1][s] within phone, or cross-phone */
                fwd_trans[jj] = NEG_INF;
                fwd_from[jj]  = -1;

                if (s > 0) {
                    /* Within phone: state s-1 → state s */
                    double t_val = log_trans[(size_t)(s-1) * (spp+1) + s];
                    if (t_val > NEG_INF) {
                        fwd_trans[jj] = t_val;
                        fwd_from[jj]  = jj - 1;
                    }
                } else if (p > 0) {
                    /* Cross-phone: last state of previous phone → state 0 */
                    int prev_phone = p - 1;
                    int prev_j = prev_phone * spp + (spp - 1);
                    /* Get previous phone's transition matrix */
                    int prev_cursor = hmm_offsets[prev_phone];
                    /* Skip spp GMM blocks */
                    for (int ss = 0; ss < spp; ss++) {
                        int K_ss = (int)hmm_flat[prev_cursor];
                        prev_cursor += 1 + 2*K_ss + 2*K_ss*dim;
                    }
                    const double *prev_trans = hmm_flat + prev_cursor;
                    /* trans[spp-1][spp] = exit from last state */
                    double cross_t = prev_trans[(size_t)(spp-1) * (spp+1) + spp];
                    if (cross_t > NEG_INF) {
                        fwd_trans[jj] = cross_t;
                        fwd_from[jj]  = prev_j;
                    }
                }
            }
        }
    }

    /* ── Step 2: Pre-score emissions for all (frame, composite-state) pairs ──
     * emission[t * total_states + j] = log P(features[t] | state j)
     * OpenMP parallelizes over composite states (each is independent). */
    double *emission = (double *)malloc(
        (size_t)num_frames * total_states * sizeof(double)
    );
    if (!emission) {
        free(cs_phone); free(cs_state); free(cs_K);
        free(cs_w); free(cs_nc); free(cs_m); free(cs_iv);
        free(self_trans); free(fwd_trans); free(fwd_from);
        return NEG_INF;
    }

#ifdef HAVE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < total_states; j++) {
        const double *w  = cs_w[j];
        const double *nc = cs_nc[j];
        const double *m  = cs_m[j];
        const double *iv = cs_iv[j];
        int K = cs_K[j];
        for (int t = 0; t < num_frames; t++) {
            emission[(size_t)t * total_states + j] =
                gmm_log_likelihood_c(K, dim, w, nc, m, iv,
                                     features_flat + (size_t)t * dim);
        }
    }

    /* ── Step 3: Viterbi trellis fill (sequential over frames) ───────────── */
    /* Use two alternating rows to avoid T×S allocation of viterbi matrix.
     * We keep the full backptr matrix to enable backtrace. */
    double *vit_prev = (double *)malloc((size_t)total_states * sizeof(double));
    double *vit_cur  = (double *)malloc((size_t)total_states * sizeof(double));
    int    *backptr  = (int    *)malloc((size_t)num_frames * total_states * sizeof(int));

    if (!vit_prev || !vit_cur || !backptr) {
        free(emission); free(vit_prev); free(vit_cur); free(backptr);
        free(cs_phone); free(cs_state); free(cs_K);
        free(cs_w); free(cs_nc); free(cs_m); free(cs_iv);
        free(self_trans); free(fwd_trans); free(fwd_from);
        return NEG_INF;
    }

    /* Initialize: frame 0, only composite state 0 is reachable */
    for (int j = 0; j < total_states; j++) vit_prev[j] = NEG_INF;
    vit_prev[0] = emission[0];  /* t=0, state=0 */
    /* Backptr row 0: all self */
    for (int j = 0; j < total_states; j++) backptr[j] = j;

    /* Fill trellis frames 1..T-1 */
    for (int t = 1; t < num_frames; t++) {
        const double *em_t = emission + (size_t)t * total_states;
        int *bp_t = backptr + (size_t)t * total_states;

        for (int j = 0; j < total_states; j++) {
            /* Self-loop */
            double best  = vit_prev[j] + self_trans[j];
            int    bprev = j;

            /* Forward transition */
            int from_j = fwd_from[j];
            if (from_j >= 0) {
                double s2 = vit_prev[from_j] + fwd_trans[j];
                if (s2 > best) { best = s2; bprev = from_j; }
            }

            vit_cur[j] = best + em_t[j];
            bp_t[j]    = bprev;
        }

        /* Swap rows */
        double *tmp = vit_prev; vit_prev = vit_cur; vit_cur = tmp;
    }

    /* ── Step 4: Find best final state ────────────────────────────────────── */
    double best_score = NEG_INF;
    int    best_state = total_states - 1;
    for (int j = 0; j < total_states; j++) {
        if (vit_prev[j] > best_score) {
            best_score = vit_prev[j];
            best_state = j;
        }
    }

    /* ── Step 5: Backtrace ────────────────────────────────────────────────── */
    int *state_path = (int *)malloc((size_t)num_frames * sizeof(int));
    if (!state_path) best_score = NEG_INF;
    else {
        state_path[num_frames - 1] = best_state;
        for (int t = num_frames - 2; t >= 0; t--) {
            int next = state_path[t + 1];
            int prev = backptr[(size_t)(t + 1) * total_states + next];
            state_path[t] = (prev >= 0 && prev < total_states) ? prev : 0;
        }
        /* Write output */
        for (int t = 0; t < num_frames; t++) {
            int s = state_path[t];
            if (s >= total_states) s = total_states - 1;
            out_phone_idx[t] = cs_phone[s];
            out_state_idx[t] = cs_state[s];
        }
    }

    /* ── Cleanup ──────────────────────────────────────────────────────────── */
    free(state_path);
    free(emission);
    free(vit_prev); free(vit_cur);
    free(backptr);
    free(cs_phone); free(cs_state); free(cs_K);
    free(cs_w); free(cs_nc); free(cs_m); free(cs_iv);
    free(self_trans); free(fwd_trans); free(fwd_from);

    return best_score;
}

/* ── accumulate_stats_c ───────────────────────────────────────────────────── */
void accumulate_stats_c(
    const double *features_flat,
    int           num_frames,
    int           dim,
    const int    *phone_idx,
    const int    *state_idx,
    const int    *phone_ids,
    int           num_phones,
    int           spp,
    int           K,
    const double *gmm_weights,
    const double *gmm_log_nc,
    const double *gmm_means,
    const double *gmm_inv_vars,
    double       *acc_count,
    double       *acc_mean_sum,
    double       *acc_var_sum
) {
    double log_resp[64];  /* stack buffer; K ≤ 32 in practice */

    for (int t = 0; t < num_frames; t++) {
        int p = phone_idx[t];
        int s = state_idx[t];
        if (p < 0 || p >= num_phones) continue;

        int global_state = phone_ids[p] * spp + s;
        /* Offsets into flat GMM arrays */
        size_t gw_off   = (size_t)global_state * K;
        size_t gm_off   = (size_t)global_state * K * dim;

        const double *x      = features_flat + (size_t)t * dim;
        const double *w      = gmm_weights  + gw_off;
        const double *nc     = gmm_log_nc   + gw_off;
        const double *means  = gmm_means    + gm_off;
        const double *inv_v  = gmm_inv_vars + gm_off;

        /* E-step: soft responsibilities */
        gmm_log_responsibilities_c(K, dim, w, nc, means, inv_v, x, log_resp);

        /* Accumulate */
        double *ac  = acc_count    + gw_off;
        double *ams = acc_mean_sum + gm_off;
        double *avs = acc_var_sum  + gm_off;

        for (int k = 0; k < K; k++) {
            double resp = exp(log_resp[k]);
            ac[k] += resp;

            double *ams_k = ams + (size_t)k * dim;
            double *avs_k = avs + (size_t)k * dim;
            int d = 0;
            /* 4-wide unroll */
            for (; d + 3 < dim; d += 4) {
                double xd0 = x[d],   xd1 = x[d+1], xd2 = x[d+2], xd3 = x[d+3];
                double r0 = resp * xd0, r1 = resp * xd1,
                       r2 = resp * xd2, r3 = resp * xd3;
                ams_k[d]   += r0; avs_k[d]   += r0 * xd0;
                ams_k[d+1] += r1; avs_k[d+1] += r1 * xd1;
                ams_k[d+2] += r2; avs_k[d+2] += r2 * xd2;
                ams_k[d+3] += r3; avs_k[d+3] += r3 * xd3;
            }
            for (; d < dim; d++) {
                double xd = x[d];
                double r  = resp * xd;
                ams_k[d] += r;
                avs_k[d] += r * xd;
            }
        }
    }
}
