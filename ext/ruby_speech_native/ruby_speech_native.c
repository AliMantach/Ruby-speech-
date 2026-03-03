/* ============================================================================
 * ruby_speech_native.c — Ruby C extension: RubySpeech::Native
 * ============================================================================
 *
 * Exposes the following singleton methods on RubySpeech::Native:
 *
 *   Math utilities:
 *     Native.log_sum_exp(array)              → Float
 *     Native.mean_vector(matrix_flat, n, dim) → Array<Float>
 *     Native.variance_vector(matrix_flat, n, dim, mean_flat) → Array<Float>
 *
 *   GMM scoring (hot path — called per frame per state):
 *     Native.gmm_log_likelihood(K, D, weights, log_nc, means_flat, inv_var_flat, x)
 *     Native.gmm_log_responsibilities(K, D, weights, log_nc, means_flat, inv_var_flat, x)
 *     Native.gmm_log_likelihood_batch(K, D, weights, log_nc, means_flat, inv_var_flat,
 *                                     features_flat, num_frames)
 *
 *   Viterbi (core EM E-step):
 *     Native.embedded_viterbi_align(features_flat, num_frames, dim,
 *                                   hmm_flat, hmm_offsets, num_phones, spp)
 *       → [phone_idx_array, state_idx_array, log_likelihood]
 *
 *     Native.accumulate_stats(features_flat, num_frames, dim,
 *                             phone_idx, state_idx, phone_ids,
 *                             spp, K, gmm_flat,
 *                             acc_count, acc_mean_sum, acc_var_sum)
 *       (modifies acc_* arrays in place)
 *
 *   MFCC extraction:
 *     Native.mfcc_extract(samples, config_hash) → Array<Array<Float>>
 *
 * ── Data format conventions ──────────────────────────────────────────────────
 *
 * All flat arrays are Ruby Array<Float> (or Array<Integer> for indices).
 * Matrix M[i,j] (rows=i, cols=j) is stored row-major: M[i*ncols + j].
 *
 * hmm_flat encoding — see viterbi_native.h for full description.
 * gmm_flat for accumulate_stats: [global_state * K * (1+1+D+D)] layout,
 *   i.e. for state gs, component k:
 *     weights[gs*K + k]
 *     log_nc [gs*K + k]
 *     means  [gs*K*D + k*D + d]
 *     inv_var[gs*K*D + k*D + d]
 * ============================================================================ */

#include "ruby.h"
#include "math_native.h"
#include "gmm_native.h"
#include "viterbi_native.h"
#include "decoder_native.h"
#include "mfcc_native.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ── Helpers: Ruby Array ↔ C double/int ────────────────────────────────────── */

/* Convert Ruby Array<Numeric> to a malloc'd C double array.
 * Sets *len to the array length. Caller must free(). */
static double *rb_ary_to_double(VALUE rb_ary, int *len) {
    Check_Type(rb_ary, T_ARRAY);
    long n = RARRAY_LEN(rb_ary);
    *len = (int)n;
    double *buf = (double *)malloc((size_t)n * sizeof(double));
    if (!buf) rb_raise(rb_eNoMemError, "Failed to allocate C buffer");
    for (long i = 0; i < n; i++) {
        buf[i] = NUM2DBL(RARRAY_AREF(rb_ary, i));
    }
    return buf;
}

/* Convert Ruby Array<Integer> to malloc'd C int array */
static int *rb_ary_to_int(VALUE rb_ary, int *len) {
    Check_Type(rb_ary, T_ARRAY);
    long n = RARRAY_LEN(rb_ary);
    *len = (int)n;
    int *buf = (int *)malloc((size_t)n * sizeof(int));
    if (!buf) rb_raise(rb_eNoMemError, "Failed to allocate C buffer");
    for (long i = 0; i < n; i++) {
        buf[i] = NUM2INT(RARRAY_AREF(rb_ary, i));
    }
    return buf;
}

/* Wrap a C double array as a Ruby Array<Float> */
static VALUE c_double_to_rb_ary(const double *buf, int n) {
    VALUE ary = rb_ary_new_capa(n);
    for (int i = 0; i < n; i++) {
        rb_ary_push(ary, rb_float_new(buf[i]));
    }
    return ary;
}

/* ── Math utilities ─────────────────────────────────────────────────────────── */

/* Native.log_sum_exp(array) → Float */
static VALUE rb_native_log_sum_exp(VALUE self, VALUE rb_values) {
    int n;
    double *vals = rb_ary_to_double(rb_values, &n);
    double result = log_sum_exp_c(vals, n);
    free(vals);
    return rb_float_new(result);
}

/* Native.mean_vector(matrix_flat, n, dim) → Array<Float>[dim] */
static VALUE rb_native_mean_vector(VALUE self,
                                   VALUE rb_mat, VALUE rb_n, VALUE rb_dim) {
    int _len;
    double *mat = rb_ary_to_double(rb_mat, &_len);
    int n   = NUM2INT(rb_n);
    int dim = NUM2INT(rb_dim);
    double *out = (double *)calloc((size_t)dim, sizeof(double));
    if (!out) { free(mat); rb_raise(rb_eNoMemError, "mean_vector alloc"); }
    mean_vector_c(mat, n, dim, out);
    free(mat);
    VALUE result = c_double_to_rb_ary(out, dim);
    free(out);
    return result;
}

/* Native.variance_vector(matrix_flat, n, dim, mean_flat) → Array<Float>[dim] */
static VALUE rb_native_variance_vector(VALUE self,
    VALUE rb_mat, VALUE rb_n, VALUE rb_dim, VALUE rb_mean) {
    int _len;
    double *mat  = rb_ary_to_double(rb_mat,  &_len);
    double *mean = rb_ary_to_double(rb_mean, &_len);
    int n   = NUM2INT(rb_n);
    int dim = NUM2INT(rb_dim);
    double *out = (double *)calloc((size_t)dim, sizeof(double));
    if (!out) { free(mat); free(mean); rb_raise(rb_eNoMemError, "var_vector alloc"); }
    variance_vector_c(mat, n, dim, mean, out);
    free(mat); free(mean);
    VALUE result = c_double_to_rb_ary(out, dim);
    free(out);
    return result;
}

/* ── GMM scoring ─────────────────────────────────────────────────────────────
 * Native.gmm_log_likelihood(K, D, weights, log_nc, means_flat, inv_var_flat, x) */
static VALUE rb_native_gmm_log_likelihood(VALUE self,
    VALUE rb_K, VALUE rb_D,
    VALUE rb_weights, VALUE rb_log_nc,
    VALUE rb_means, VALUE rb_inv_var,
    VALUE rb_x)
{
    int K = NUM2INT(rb_K);
    int D = NUM2INT(rb_D);
    int _len;
    double *weights = rb_ary_to_double(rb_weights, &_len);
    double *log_nc  = rb_ary_to_double(rb_log_nc,  &_len);
    double *means   = rb_ary_to_double(rb_means,   &_len);
    double *inv_var = rb_ary_to_double(rb_inv_var,  &_len);
    double *x       = rb_ary_to_double(rb_x,        &_len);

    double result = gmm_log_likelihood_c(K, D, weights, log_nc, means, inv_var, x);

    free(weights); free(log_nc); free(means); free(inv_var); free(x);
    return rb_float_new(result);
}

/* Native.gmm_log_responsibilities(K, D, weights, log_nc, means_flat, inv_var_flat, x)
 * → Array<Float>[K] */
static VALUE rb_native_gmm_log_responsibilities(VALUE self,
    VALUE rb_K, VALUE rb_D,
    VALUE rb_weights, VALUE rb_log_nc,
    VALUE rb_means, VALUE rb_inv_var,
    VALUE rb_x)
{
    int K = NUM2INT(rb_K);
    int D = NUM2INT(rb_D);
    int _len;
    double *weights = rb_ary_to_double(rb_weights, &_len);
    double *log_nc  = rb_ary_to_double(rb_log_nc,  &_len);
    double *means   = rb_ary_to_double(rb_means,   &_len);
    double *inv_var = rb_ary_to_double(rb_inv_var,  &_len);
    double *x       = rb_ary_to_double(rb_x,        &_len);
    double *log_resp = (double *)malloc((size_t)K * sizeof(double));
    if (!log_resp) {
        free(weights); free(log_nc); free(means); free(inv_var); free(x);
        rb_raise(rb_eNoMemError, "gmm_log_responsibilities alloc");
    }

    gmm_log_responsibilities_c(K, D, weights, log_nc, means, inv_var, x, log_resp);

    free(weights); free(log_nc); free(means); free(inv_var); free(x);
    VALUE result = c_double_to_rb_ary(log_resp, K);
    free(log_resp);
    return result;
}

/* ── Viterbi alignment ───────────────────────────────────────────────────────
 *
 * Native.embedded_viterbi_align(features_flat, num_frames, dim,
 *                               hmm_flat, hmm_offsets, num_phones, spp)
 * → [phone_idx_array, state_idx_array, log_likelihood]
 */
static VALUE rb_native_embedded_viterbi_align(VALUE self,
    VALUE rb_features, VALUE rb_num_frames, VALUE rb_dim,
    VALUE rb_hmm_flat, VALUE rb_hmm_offsets,
    VALUE rb_num_phones, VALUE rb_spp)
{
    int num_frames  = NUM2INT(rb_num_frames);
    int dim         = NUM2INT(rb_dim);
    int num_phones  = NUM2INT(rb_num_phones);
    int spp         = NUM2INT(rb_spp);

    int _len;
    double *features  = rb_ary_to_double(rb_features,  &_len);
    double *hmm_flat  = rb_ary_to_double(rb_hmm_flat,  &_len);
    int    *hmm_offs  = rb_ary_to_int(rb_hmm_offsets,  &_len);

    int *phone_idx = (int *)malloc((size_t)num_frames * sizeof(int));
    int *state_idx = (int *)malloc((size_t)num_frames * sizeof(int));
    if (!phone_idx || !state_idx) {
        free(features); free(hmm_flat); free(hmm_offs);
        free(phone_idx); free(state_idx);
        rb_raise(rb_eNoMemError, "viterbi output alloc");
    }

    double log_lik = embedded_viterbi_align_c(
        features, num_frames, dim,
        hmm_flat, hmm_offs, num_phones, spp,
        phone_idx, state_idx
    );

    free(features); free(hmm_flat); free(hmm_offs);

    /* Build Ruby result arrays */
    VALUE rb_phone_idx = rb_ary_new_capa(num_frames);
    VALUE rb_state_idx = rb_ary_new_capa(num_frames);
    for (int t = 0; t < num_frames; t++) {
        rb_ary_push(rb_phone_idx, INT2NUM(phone_idx[t]));
        rb_ary_push(rb_state_idx, INT2NUM(state_idx[t]));
    }
    free(phone_idx); free(state_idx);

    return rb_ary_new_from_args(3,
        rb_phone_idx,
        rb_state_idx,
        rb_float_new(log_lik)
    );
}

/* ── Accumulate stats ────────────────────────────────────────────────────────
 *
 * Native.accumulate_stats(
 *   features_flat, num_frames, dim,
 *   phone_idx, state_idx, phone_ids,
 *   spp, K,
 *   gmm_weights_flat, gmm_log_nc_flat, gmm_means_flat, gmm_inv_var_flat,
 *   acc_count, acc_mean_sum, acc_var_sum
 * )
 * Modifies acc_count, acc_mean_sum, acc_var_sum Ruby arrays in place.
 * Returns nil.
 */
static VALUE rb_native_accumulate_stats(VALUE self,
    VALUE rb_features, VALUE rb_num_frames, VALUE rb_dim,
    VALUE rb_phone_idx, VALUE rb_state_idx, VALUE rb_phone_ids,
    VALUE rb_spp, VALUE rb_K,
    VALUE rb_gmm_weights, VALUE rb_gmm_log_nc,
    VALUE rb_gmm_means,   VALUE rb_gmm_inv_var,
    VALUE rb_acc_count,   VALUE rb_acc_mean_sum, VALUE rb_acc_var_sum)
{
    int num_frames = NUM2INT(rb_num_frames);
    int dim        = NUM2INT(rb_dim);
    int spp        = NUM2INT(rb_spp);
    int K          = NUM2INT(rb_K);
    int _len, num_phones;

    double *features    = rb_ary_to_double(rb_features,    &_len);
    int    *phone_idx   = rb_ary_to_int(rb_phone_idx,      &_len);
    int    *state_idx   = rb_ary_to_int(rb_state_idx,      &_len);
    int    *phone_ids   = rb_ary_to_int(rb_phone_ids,      &num_phones);
    double *gmm_weights = rb_ary_to_double(rb_gmm_weights, &_len);
    double *gmm_log_nc  = rb_ary_to_double(rb_gmm_log_nc,  &_len);
    double *gmm_means   = rb_ary_to_double(rb_gmm_means,   &_len);
    double *gmm_inv_var = rb_ary_to_double(rb_gmm_inv_var,  &_len);

    /* acc_* are large flat arrays shared across utterances.
     * We read them from Ruby, update in C, then write back. */
    int cnt_len, ms_len, vs_len;
    double *acc_count    = rb_ary_to_double(rb_acc_count,    &cnt_len);
    double *acc_mean_sum = rb_ary_to_double(rb_acc_mean_sum, &ms_len);
    double *acc_var_sum  = rb_ary_to_double(rb_acc_var_sum,  &vs_len);

    accumulate_stats_c(
        features, num_frames, dim,
        phone_idx, state_idx, phone_ids, num_phones,
        spp, K,
        gmm_weights, gmm_log_nc, gmm_means, gmm_inv_var,
        acc_count, acc_mean_sum, acc_var_sum
    );

    /* Write updated accumulators back into Ruby arrays */
    for (int i = 0; i < cnt_len; i++)
        RARRAY_ASET(rb_acc_count, i, rb_float_new(acc_count[i]));
    for (int i = 0; i < ms_len; i++)
        RARRAY_ASET(rb_acc_mean_sum, i, rb_float_new(acc_mean_sum[i]));
    for (int i = 0; i < vs_len; i++)
        RARRAY_ASET(rb_acc_var_sum, i, rb_float_new(acc_var_sum[i]));

    free(features); free(phone_idx); free(state_idx); free(phone_ids);
    free(gmm_weights); free(gmm_log_nc); free(gmm_means); free(gmm_inv_var);
    free(acc_count); free(acc_mean_sum); free(acc_var_sum);

    return Qnil;
}

/* ── MFCC extraction ─────────────────────────────────────────────────────────
 *
 * Native.mfcc_extract(samples, config_hash)
 *   samples     — Array<Integer> (int16 PCM values)
 *   config_hash — Hash matching MFCCConfig fields (symbol keys)
 * Returns Array<Array<Float>> of shape [num_frames][feature_dim]
 */
static VALUE rb_native_mfcc_extract(VALUE self, VALUE rb_samples, VALUE rb_config) {
    Check_Type(rb_config, T_HASH);

    /* Build MFCCConfig from Ruby hash */
    MFCCConfig cfg;
    #define GET_INT(key, field, def) \
        do { VALUE v = rb_hash_aref(rb_config, ID2SYM(rb_intern(key))); \
             cfg.field = NIL_P(v) ? (def) : NUM2INT(v); } while(0)
    #define GET_DBL(key, field, def) \
        do { VALUE v = rb_hash_aref(rb_config, ID2SYM(rb_intern(key))); \
             cfg.field = NIL_P(v) ? (def) : NUM2DBL(v); } while(0)
    #define GET_BOOL(key, field, def) \
        do { VALUE v = rb_hash_aref(rb_config, ID2SYM(rb_intern(key))); \
             cfg.field = NIL_P(v) ? (def) : (RTEST(v) ? 1 : 0); } while(0)

    GET_INT ("sample_rate",            sample_rate,            16000);
    GET_DBL ("frame_length_ms",        frame_length_ms,        25.0);
    GET_DBL ("frame_shift_ms",         frame_shift_ms,         10.0);
    GET_INT ("num_mel_filters",        num_mel_filters,        26);
    GET_INT ("num_cepstra",            num_cepstra,            13);
    GET_INT ("fft_size",               fft_size,               512);
    GET_DBL ("low_freq",               low_freq,               0.0);
    GET_DBL ("high_freq",              high_freq,              8000.0);
    GET_DBL ("pre_emphasis",           pre_emphasis,           0.97);
    GET_DBL ("cepstral_lifter",        cepstral_lifter,        22.0);
    GET_BOOL("use_deltas",             use_deltas,             1);
    GET_BOOL("use_delta_deltas",       use_delta_deltas,       1);
    GET_BOOL("use_cmvn",               use_cmvn,               1);
    GET_BOOL("cmvn_normalize_variance",cmvn_normalize_variance,1);

    #undef GET_INT
    #undef GET_DBL
    #undef GET_BOOL

    /* Convert samples — handle both int16 and float (normalized to [-1,1]) */
    Check_Type(rb_samples, T_ARRAY);
    long num_samples = RARRAY_LEN(rb_samples);
    short *samples = (short *)malloc((size_t)num_samples * sizeof(short));
    if (!samples) rb_raise(rb_eNoMemError, "mfcc_extract: samples alloc");
    for (long i = 0; i < num_samples; i++) {
        VALUE v = RARRAY_AREF(rb_samples, i);
        if (RB_FLOAT_TYPE_P(v)) {
            /* Float input (normalized [-1,1]): scale back to int16 */
            double d = NUM2DBL(v);
            double scaled = d * 32768.0;
            if (scaled > 32767.0) scaled = 32767.0;
            if (scaled < -32768.0) scaled = -32768.0;
            samples[i] = (short)scaled;
        } else {
            samples[i] = (short)NUM2INT(v);
        }
    }

    /* Create extractor */
    MFCCExtractor *ext = mfcc_extractor_create(&cfg);
    if (!ext) { free(samples); rb_raise(rb_eRuntimeError, "mfcc_extractor_create failed"); }

    int T   = mfcc_num_frames(ext, (int)num_samples);
    int dim = mfcc_feature_dim(ext);
    double *out = (double *)malloc((size_t)T * dim * sizeof(double));
    if (!out) {
        free(samples); mfcc_extractor_free(ext);
        rb_raise(rb_eNoMemError, "mfcc_extract: output alloc");
    }

    int actual_frames = 0;
    int rc = mfcc_extract_c(ext, samples, (int)num_samples, out, &actual_frames);
    free(samples);
    mfcc_extractor_free(ext);

    if (rc != 0) {
        free(out);
        rb_raise(rb_eRuntimeError, "mfcc_extract_c returned error");
    }

    /* Build nested Ruby array [num_frames][dim] */
    VALUE result = rb_ary_new_capa(actual_frames);
    for (int t = 0; t < actual_frames; t++) {
        VALUE frame = rb_ary_new_capa(dim);
        const double *row = out + (size_t)t * dim;
        for (int d = 0; d < dim; d++) {
            rb_ary_push(frame, rb_float_new(row[d]));
        }
        rb_ary_push(result, frame);
    }
    free(out);
    return result;
}

/* ── Extension init ──────────────────────────────────────────────────────────
 * Called once when Ruby does `require 'ruby_speech_native'`
 */
void Init_ruby_speech_native(void) {
    VALUE rb_mRubySpeech = rb_define_module("RubySpeech");
    VALUE rb_mNative     = rb_define_module_under(rb_mRubySpeech, "Native");

    /* Math utilities */
    rb_define_singleton_method(rb_mNative, "log_sum_exp",
        rb_native_log_sum_exp, 1);
    rb_define_singleton_method(rb_mNative, "mean_vector",
        rb_native_mean_vector, 3);
    rb_define_singleton_method(rb_mNative, "variance_vector",
        rb_native_variance_vector, 4);

    /* GMM scoring */
    rb_define_singleton_method(rb_mNative, "gmm_log_likelihood",
        rb_native_gmm_log_likelihood, 7);
    rb_define_singleton_method(rb_mNative, "gmm_log_responsibilities",
        rb_native_gmm_log_responsibilities, 7);

    /* Viterbi alignment */
    rb_define_singleton_method(rb_mNative, "embedded_viterbi_align",
        rb_native_embedded_viterbi_align, 7);

    /* EM stat accumulation */
    rb_define_singleton_method(rb_mNative, "accumulate_stats",
        rb_native_accumulate_stats, 15);

    /* MFCC extraction */
    rb_define_singleton_method(rb_mNative, "mfcc_extract",
        rb_native_mfcc_extract, 2);

    /* Decoder: fast word-level Viterbi using pre-scored emission tables */
    rb_define_singleton_method(rb_mNative, "precompute_emit",
        rb_native_precompute_emit, 7);
    rb_define_singleton_method(rb_mNative, "extract_transitions",
        rb_native_extract_transitions, 5);
    rb_define_singleton_method(rb_mNative, "score_all_words",
        rb_native_score_all_words, 10);
}
