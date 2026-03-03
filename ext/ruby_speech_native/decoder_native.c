/* ============================================================================
 * decoder_native.c — Fast word-level Viterbi decoder
 * ============================================================================
 *
 * Key optimisations:
 *
 *  1. Emission pre-computation (precompute_emit_c):
 *       All GMM evaluations happen once per utterance, not once per
 *       (frame × word × state).  The hot path in score_all_words_c is
 *       pure array arithmetic.
 *
 *  2. OpenMP word-parallelism (score_all_words_c):
 *       Every word at a given frame is independent → trivially parallel.
 *       With 8 cores and 2000 words: ~250 words/core per call.
 *
 *  3. Stack-allocated Viterbi buffers:
 *       Words up to 128 composite states use stack memory, avoiding
 *       malloc/free overhead in the parallel loop.
 *
 *  4. Flat 1-D arrays everywhere:
 *       emit_flat, trans_flat, prev/curr rows — cache-friendly layout.
 * ============================================================================ */

#include "decoder_native.h"
#include "gmm_native.h"

#include <math.h>
#include <float.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_OPENMP
#  include <omp.h>
#endif

/* ── Internal: parse one GMM block from hmm_flat ─────────────────────────── */
/*
 * GMM block layout at hmm_flat[offset]:
 *   [0]          K  (stored as double, cast to int)
 *   [1..K]       weights[K]
 *   [K+1..2K]    log_normconsts[K]
 *   [2K+1..]     means[K*D]
 *   [..]         inv_variances[K*D]
 * Returns number of doubles consumed.
 */
static int dec_parse_gmm_block(
    const double  *hmm_flat,
    int            offset,
    int            D,
    int           *out_K,
    const double **out_w,
    const double **out_nc,
    const double **out_m,
    const double **out_iv
) {
    int K     = (int)hmm_flat[offset];
    *out_K    = K;
    *out_w    = hmm_flat + offset + 1;
    *out_nc   = hmm_flat + offset + 1 + K;
    *out_m    = hmm_flat + offset + 1 + 2 * K;
    *out_iv   = hmm_flat + offset + 1 + 2 * K + (long)K * D;
    return 1 + 2 * K + 2 * (int)((long)K * D);
}

/* ── precompute_emit_c ───────────────────────────────────────────────────── */

void precompute_emit_c(
    int           num_phones,
    int           spp,
    int           num_frames,
    int           dim,
    const double *hmm_flat,
    const int    *hmm_offsets,
    const double *features_flat,
    double       *emit_out
) {
    int total = num_phones * spp;

    /* Arrays of pointers/ints per composite (phone, state) pair */
    int          *K_arr  = (int          *)malloc((size_t)total * sizeof(int));
    const double **w_arr  = (const double **)malloc((size_t)total * sizeof(double *));
    const double **nc_arr = (const double **)malloc((size_t)total * sizeof(double *));
    const double **m_arr  = (const double **)malloc((size_t)total * sizeof(double *));
    const double **iv_arr = (const double **)malloc((size_t)total * sizeof(double *));

    if (!K_arr || !w_arr || !nc_arr || !m_arr || !iv_arr) {
        free(K_arr); free(w_arr); free(nc_arr); free(m_arr); free(iv_arr);
        return;
    }

    /* Parse all GMM blocks once (sequential) */
    for (int p = 0; p < num_phones; p++) {
        int offset = hmm_offsets[p];
        for (int s = 0; s < spp; s++) {
            int j = p * spp + s;
            int consumed = dec_parse_gmm_block(
                hmm_flat, offset, dim,
                &K_arr[j], &w_arr[j], &nc_arr[j], &m_arr[j], &iv_arr[j]
            );
            offset += consumed;
        }
    }

    /* Compute emissions — parallelise over (phone,state) × frame */
#ifdef HAVE_OPENMP
#   pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int j = 0; j < total; j++) {
        for (int t = 0; t < num_frames; t++) {
            int p   = j / spp;
            int s   = j % spp;
            long ix = (long)p * spp * num_frames + (long)s * num_frames + t;
            emit_out[ix] = gmm_log_likelihood_c(
                K_arr[j], dim,
                w_arr[j], nc_arr[j], m_arr[j], iv_arr[j],
                features_flat + (size_t)t * dim
            );
        }
    }

    free(K_arr); free(w_arr); free(nc_arr); free(m_arr); free(iv_arr);
}

/* ── extract_transitions_c ───────────────────────────────────────────────── */

void extract_transitions_c(
    int           num_phones,
    int           spp,
    int           dim,
    const double *hmm_flat,
    const int    *hmm_offsets,
    double       *trans_out
) {
    int trans_stride = (spp + 1) * (spp + 1);

    for (int p = 0; p < num_phones; p++) {
        int offset = hmm_offsets[p];
        /* Skip spp GMM blocks */
        for (int s = 0; s < spp; s++) {
            int K     = (int)hmm_flat[offset];
            offset   += 1 + 2 * K + 2 * (int)((long)K * dim);
        }
        /* Copy transition matrix */
        memcpy(
            trans_out + (long)p * trans_stride,
            hmm_flat  + offset,
            (size_t)trans_stride * sizeof(double)
        );
    }
}

/* ── score_all_words_c ───────────────────────────────────────────────────── */

void score_all_words_c(
    const double *emit_flat,
    int           num_phones,
    int           spp,
    int           num_frames,
    int           start_frame,
    const int    *word_phone_seqs,
    const int    *word_seq_offsets,
    const int    *word_seq_lengths,
    int           num_words,
    const double *trans_flat,
    double       *out_scores,
    int          *out_end_frames
) {
    (void)num_phones;  /* used only via emit_flat / trans_flat indexing */

    const double NINF        = -DBL_MAX;
    const int    trans_stride = (spp + 1) * (spp + 1);
    const long   emit_T       = (long)num_frames;

#ifdef HAVE_OPENMP
#   pragma omp parallel for schedule(dynamic, 4) if(num_words >= 8)
#endif
    for (int w = 0; w < num_words; w++) {
        int ph_start     = word_seq_offsets[w];
        int ph_len       = word_seq_lengths[w];
        int total_states = ph_len * spp;

        /* Maximum frames to consider for this word */
        int max_t = total_states * 10;
        int remain = num_frames - start_frame;
        if (max_t > remain) max_t = remain;

        if (max_t < ph_len || total_states == 0) {
            out_scores[w]     = NINF;
            out_end_frames[w] = start_frame;
            continue;
        }

        /* Viterbi working buffers — use stack for short words */
        double  stack_buf[256];   /* 2 × 128 states on stack */
        double *buf       = NULL;
        int     use_heap  = (total_states * 2 > 256);

        if (use_heap) {
            buf = (double *)malloc((size_t)total_states * 2 * sizeof(double));
            if (!buf) {
                out_scores[w]     = NINF;
                out_end_frames[w] = start_frame;
                continue;
            }
        } else {
            buf = stack_buf;
        }

        double *prev = buf;
        double *curr = buf + total_states;

        /* Initialise: only state 0 of phone 0 reachable at start_frame */
        for (int j = 0; j < total_states; j++) prev[j] = NINF;
        {
            int p0 = word_phone_seqs[ph_start];
            prev[0] = emit_flat[(long)p0 * spp * emit_T + 0 * emit_T + start_frame];
        }

        double best_score = NINF;
        int    best_end   = start_frame;

        for (int t = 1; t < max_t; t++) {
            int fi = start_frame + t;
            if (fi >= num_frames) break;

            /* Reset curr */
            for (int j = 0; j < total_states; j++) curr[j] = NINF;

            for (int j = 0; j < total_states; j++) {
                int pi         = j / spp;
                int si         = j % spp;
                int phone_idx  = word_phone_seqs[ph_start + pi];

                /* Emission from pre-computed table */
                double em = emit_flat[(long)phone_idx * spp * emit_T
                                      + (long)si * emit_T + fi];

                /* Transition table base for this phone */
                const double *tp = trans_flat + (long)phone_idx * trans_stride;

                double bt = NINF;
                double s;

                /* ── Self-loop: si → si ─────────────────────────────── */
                s = prev[j] + tp[si * (spp + 1) + si];
                if (s > bt) bt = s;

                /* ── Forward within same phone: si-1 → si ───────────── */
                if (si > 0) {
                    int pj     = j - 1;
                    int pi_pj  = pj / spp;   /* == pi when si > 0 */
                    if (pi_pj == pi) {
                        s = prev[pj] + tp[(si - 1) * (spp + 1) + si];
                        if (s > bt) bt = s;
                    }
                }

                /* ── Cross-phone: last state of phone pi-1 → first state of phone pi ── */
                if (si == 0 && pi > 0) {
                    int pj           = (pi - 1) * spp + (spp - 1);
                    int prev_ph_idx  = word_phone_seqs[ph_start + pi - 1];
                    const double *tp_prev = trans_flat + (long)prev_ph_idx * trans_stride;
                    /* Exit transition: state (spp-1) → exit(spp) */
                    s = prev[pj] + tp_prev[(spp - 1) * (spp + 1) + spp];
                    if (s > bt) bt = s;
                }

                curr[j] = (bt > NINF) ? bt + em : NINF;
            }

            /* Swap rows */
            double *tmp = prev; prev = curr; curr = tmp;

            /* Check whether last composite state has been reached */
            double ls = prev[total_states - 1];
            if (ls > NINF && t >= ph_len - 1) {
                double norm = ls / (double)(t + 1);
                if (norm > best_score) {
                    best_score = norm;
                    best_end   = fi;
                }
            }
        }

        if (use_heap) free(buf);

        out_scores[w]     = best_score;
        out_end_frames[w] = best_end;
    }
}

/* ── Ruby wrappers ───────────────────────────────────────────────────────── */

/* Helper: Ruby Array<Float> → C double array (caller must free) */
static double *rb_ary_to_doubles(VALUE rb_ary, long *out_len) {
    *out_len = RARRAY_LEN(rb_ary);
    double *arr = (double *)ruby_xmalloc((size_t)(*out_len) * sizeof(double));
    for (long i = 0; i < *out_len; i++)
        arr[i] = NUM2DBL(rb_ary_entry(rb_ary, i));
    return arr;
}

/* Helper: Ruby Array<Integer> → C int array (caller must free) */
static int *rb_ary_to_ints(VALUE rb_ary, long *out_len) {
    *out_len = RARRAY_LEN(rb_ary);
    int *arr = (int *)ruby_xmalloc((size_t)(*out_len) * sizeof(int));
    for (long i = 0; i < *out_len; i++)
        arr[i] = NUM2INT(rb_ary_entry(rb_ary, i));
    return arr;
}

/* ── rb_native_precompute_emit ───────────────────────────────────────────── */
/*
 * Native.precompute_emit(features_flat, num_frames, dim,
 *                        hmm_flat, hmm_offsets, num_phones, spp)
 * → String (packed double[num_phones × spp × num_frames])
 */
VALUE rb_native_precompute_emit(VALUE self,
    VALUE rb_features_flat, VALUE rb_num_frames, VALUE rb_dim,
    VALUE rb_hmm_flat, VALUE rb_hmm_offsets, VALUE rb_num_phones, VALUE rb_spp)
{
    int num_frames = NUM2INT(rb_num_frames);
    int dim        = NUM2INT(rb_dim);
    int num_phones = NUM2INT(rb_num_phones);
    int spp        = NUM2INT(rb_spp);

    long feat_len, hmm_len, off_len;
    double *features_flat = rb_ary_to_doubles(rb_features_flat, &feat_len);
    double *hmm_flat      = rb_ary_to_doubles(rb_hmm_flat,      &hmm_len);
    int    *hmm_offsets   = rb_ary_to_ints(rb_hmm_offsets,      &off_len);

    size_t emit_size = (size_t)num_phones * spp * num_frames;
    double *emit_out = (double *)ruby_xmalloc(emit_size * sizeof(double));

    precompute_emit_c(
        num_phones, spp, num_frames, dim,
        hmm_flat, hmm_offsets, features_flat,
        emit_out
    );

    ruby_xfree(features_flat);
    ruby_xfree(hmm_flat);
    ruby_xfree(hmm_offsets);

    /* Return as packed binary String — Ruby copies bytes into managed memory */
    VALUE result = rb_str_new((char *)emit_out, (long)(emit_size * sizeof(double)));
    ruby_xfree(emit_out);
    return result;
}

/* ── rb_native_extract_transitions ──────────────────────────────────────── */
/*
 * Native.extract_transitions(hmm_flat, hmm_offsets, num_phones, spp, dim)
 * → String (packed double[num_phones × (spp+1)²])
 */
VALUE rb_native_extract_transitions(VALUE self,
    VALUE rb_hmm_flat, VALUE rb_hmm_offsets,
    VALUE rb_num_phones, VALUE rb_spp, VALUE rb_dim)
{
    int num_phones = NUM2INT(rb_num_phones);
    int spp        = NUM2INT(rb_spp);
    int dim        = NUM2INT(rb_dim);

    long hmm_len, off_len;
    double *hmm_flat    = rb_ary_to_doubles(rb_hmm_flat,    &hmm_len);
    int    *hmm_offsets = rb_ary_to_ints(rb_hmm_offsets,    &off_len);

    int    trans_stride = (spp + 1) * (spp + 1);
    size_t out_size     = (size_t)num_phones * trans_stride;
    double *trans_out   = (double *)ruby_xmalloc(out_size * sizeof(double));

    extract_transitions_c(num_phones, spp, dim, hmm_flat, hmm_offsets, trans_out);

    ruby_xfree(hmm_flat);
    ruby_xfree(hmm_offsets);

    VALUE result = rb_str_new((char *)trans_out, (long)(out_size * sizeof(double)));
    ruby_xfree(trans_out);
    return result;
}

/* ── rb_native_score_all_words ───────────────────────────────────────────── */
/*
 * Native.score_all_words(emit_packed, num_phones, spp, num_frames,
 *                        start_frame,
 *                        word_seqs_flat, word_seq_offsets, word_seq_lengths,
 *                        num_words, trans_packed)
 * → [Array<Float> scores, Array<Integer> end_frames]
 */
VALUE rb_native_score_all_words(VALUE self,
    VALUE rb_emit_packed, VALUE rb_num_phones, VALUE rb_spp, VALUE rb_num_frames,
    VALUE rb_start_frame,
    VALUE rb_word_seqs_flat, VALUE rb_word_seq_offsets, VALUE rb_word_seq_lengths,
    VALUE rb_num_words,
    VALUE rb_trans_packed)
{
    int num_phones  = NUM2INT(rb_num_phones);
    int spp         = NUM2INT(rb_spp);
    int num_frames  = NUM2INT(rb_num_frames);
    int start_frame = NUM2INT(rb_start_frame);
    int num_words   = NUM2INT(rb_num_words);

    /* Packed binary → raw pointers (no copy needed) */
    const double *emit_flat  = (const double *)RSTRING_PTR(rb_emit_packed);
    const double *trans_flat = (const double *)RSTRING_PTR(rb_trans_packed);

    /* Word definitions */
    long seqs_len, off_len, len_len;
    int *word_seqs_flat    = rb_ary_to_ints(rb_word_seqs_flat,    &seqs_len);
    int *word_seq_offsets  = rb_ary_to_ints(rb_word_seq_offsets,  &off_len);
    int *word_seq_lengths  = rb_ary_to_ints(rb_word_seq_lengths,  &len_len);

    double *out_scores     = (double *)ruby_xmalloc((size_t)num_words * sizeof(double));
    int    *out_end_frames = (int    *)ruby_xmalloc((size_t)num_words * sizeof(int));

    score_all_words_c(
        emit_flat, num_phones, spp, num_frames, start_frame,
        word_seqs_flat, word_seq_offsets, word_seq_lengths, num_words,
        trans_flat,
        out_scores, out_end_frames
    );

    ruby_xfree(word_seqs_flat);
    ruby_xfree(word_seq_offsets);
    ruby_xfree(word_seq_lengths);

    /* Build return value: [scores_array, end_frames_array] */
    const double NINF    = -DBL_MAX;
    VALUE rb_scores      = rb_ary_new2(num_words);
    VALUE rb_end_frames  = rb_ary_new2(num_words);

    for (int i = 0; i < num_words; i++) {
        double sc = out_scores[i];
        rb_ary_push(rb_scores,
            sc > NINF * 0.5 ? DBL2NUM(sc) : DBL2NUM(-1e300));
        rb_ary_push(rb_end_frames, INT2NUM(out_end_frames[i]));
    }

    ruby_xfree(out_scores);
    ruby_xfree(out_end_frames);

    return rb_ary_new_from_args(2, rb_scores, rb_end_frames);
}
