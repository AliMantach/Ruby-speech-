/* ============================================================================
 * decoder_native.h — Fast word-level Viterbi decoder using pre-scored
 *                    emission tables
 * ============================================================================
 *
 * Architecture:
 *
 *  1. precompute_emit_c():
 *       Given HMM parameters + MFCC features, computes GMM log-likelihood
 *       for every (phone, state, frame) triplet ONCE and stores in a flat
 *       table.  All subsequent per-word Viterbi runs use this table as a
 *       plain array lookup, eliminating GMM calls from the hot loop.
 *
 *  2. extract_transitions_c():
 *       Strips the transition matrices from hmm_flat so score_all_words_c
 *       can look them up without re-parsing GMM blocks.
 *
 *  3. score_all_words_c():
 *       Scores every word in the vocabulary at a given start frame using
 *       the pre-computed emission table.  OpenMP parallelises over words
 *       since each word is fully independent.  Returns normalised Viterbi
 *       score and end-frame for each word.
 *
 * Ruby interface (registered in ruby_speech_native.c):
 *
 *   Native.precompute_emit(features_flat, num_frames, dim,
 *                          hmm_flat, hmm_offsets, num_phones, spp)
 *     → String  (packed double[num_phones × spp × num_frames])
 *
 *   Native.extract_transitions(hmm_flat, hmm_offsets, num_phones, spp, dim)
 *     → String  (packed double[num_phones × (spp+1)²])
 *
 *   Native.score_all_words(emit_packed, num_phones, spp, num_frames,
 *                          start_frame,
 *                          word_seqs_flat, word_seq_offsets,
 *                          word_seq_lengths, num_words,
 *                          trans_packed)
 *     → [Array<Float> scores, Array<Integer> end_frames]
 *
 * ============================================================================ */

#ifndef DECODER_NATIVE_H
#define DECODER_NATIVE_H

#include "ruby.h"
#include <float.h>

/* ── C-level functions (called by Ruby wrappers) ───────────────────────────── */

/*
 * precompute_emit_c
 *
 * Fills emit_out[p * spp * T + s * T + t] with the GMM log-likelihood of
 * phone p, HMM state s, at frame t.
 *
 * hmm_flat format (same as embedded_viterbi_align):
 *   For each phone p at hmm_offsets[p]:
 *     For each state s in 0..spp-1:
 *       K (double cast to int), weights[K], log_nc[K],
 *       means[K*D], inv_var[K*D]
 *     Then: log_transitions[(spp+1)*(spp+1)]  (row-major)
 *
 * features_flat: row-major [num_frames × dim]
 * emit_out:      must be pre-allocated to num_phones * spp * num_frames doubles
 */
void precompute_emit_c(
    int           num_phones,
    int           spp,
    int           num_frames,
    int           dim,
    const double *hmm_flat,
    const int    *hmm_offsets,
    const double *features_flat,
    double       *emit_out
);

/*
 * extract_transitions_c
 *
 * Copies the (spp+1)² transition matrix for each phone from hmm_flat into
 * trans_out[p * (spp+1)² + from*(spp+1) + to].
 *
 * trans_out must be pre-allocated to num_phones * (spp+1)² doubles.
 */
void extract_transitions_c(
    int           num_phones,
    int           spp,
    int           dim,
    const double *hmm_flat,
    const int    *hmm_offsets,
    double       *trans_out
);

/*
 * score_all_words_c
 *
 * For each word w, runs a flat Viterbi trellis starting at start_frame
 * using pre-computed emission and transition tables.
 *
 * emit_flat:        [num_phones × spp × num_frames]  (p*spp*T + s*T + fi)
 * word_phone_seqs:  flat array of phone indices; word w's phones are at
 *                   word_phone_seqs[word_seq_offsets[w]] for word_seq_lengths[w] entries
 * trans_flat:       [num_phones × (spp+1)²]           (p*(spp+1)^2 + from*(spp+1) + to)
 * out_scores:       [num_words]  normalised log-lik per frame; -DBL_MAX if unreachable
 * out_end_frames:   [num_words]  frame index where the word's last state peaked
 */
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
);

/* ── Ruby-callable wrappers ─────────────────────────────────────────────────── */

VALUE rb_native_precompute_emit(VALUE self,
    VALUE rb_features_flat, VALUE rb_num_frames, VALUE rb_dim,
    VALUE rb_hmm_flat, VALUE rb_hmm_offsets, VALUE rb_num_phones, VALUE rb_spp);

VALUE rb_native_extract_transitions(VALUE self,
    VALUE rb_hmm_flat, VALUE rb_hmm_offsets,
    VALUE rb_num_phones, VALUE rb_spp, VALUE rb_dim);

VALUE rb_native_score_all_words(VALUE self,
    VALUE rb_emit_packed, VALUE rb_num_phones, VALUE rb_spp, VALUE rb_num_frames,
    VALUE rb_start_frame,
    VALUE rb_word_seqs_flat, VALUE rb_word_seq_offsets, VALUE rb_word_seq_lengths,
    VALUE rb_num_words,
    VALUE rb_trans_packed);

#endif /* DECODER_NATIVE_H */
