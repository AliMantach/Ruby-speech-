/* ============================================================================
 * mfcc_native.c — Full MFCC pipeline in C
 * ============================================================================
 *
 * Pipeline per utterance:
 *   int16 samples
 *     → pre_emphasis()       (high-pass filter, α=0.97)
 *     → frame_signal()       (25ms frames, 10ms shift)
 *     → apply_hamming()      (per-frame windowing)
 *     → fft_iterative()      (Cooley-Tukey radix-2, pre-computed twiddles)
 *     → power_spectrum()     (|FFT|² / N, first N/2+1 bins)
 *     → apply_mel_fb()       (26 triangular filters, sparse representation)
 *     → log_mel()            (element-wise log)
 *     → apply_dct()          (DCT-II → 13 cepstral coefficients)
 *     → apply_lifter()       (sinusoidal liftering)
 *     → apply_cmvn()         (mean-variance normalization over utterance)
 *     → compute_deltas()     (Δ features, N=2)
 *     → compute_delta_deltas (ΔΔ features)
 *     → concatenate          ([static | Δ | ΔΔ] = 39 dims)
 *
 * Optimizations:
 *   - All pre-computed tables (Hamming, DCT, lifter, twiddle, bit-reversal,
 *     sparse filterbank) allocated once at extractor creation.
 *   - FFT uses pre-computed twiddle factors (no sin/cos in hot loop).
 *   - Sparse mel filterbank skips zero-weight bins (~20× fewer multiply-adds).
 *   - All per-frame buffers are pre-allocated in the extractor struct.
 *   - Frame loop uses pointer arithmetic; no index recomputation.
 * ============================================================================ */

#include "mfcc_native.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>

#ifndef M_PI
#  define M_PI 3.14159265358979323846
#endif

/* ── Sparse filterbank entry ──────────────────────────────────────────────── */
typedef struct {
    int    bin;
    double weight;
} SparseEntry;

/* ── MFCCExtractor struct ─────────────────────────────────────────────────── */
struct MFCCExtractor {
    MFCCConfig cfg;

    int frame_length;   /* samples per frame (e.g. 400) */
    int frame_shift;    /* samples per step  (e.g. 160) */
    int num_bins;       /* FFT power bins = fft_size/2 + 1 */
    int feature_dim;    /* 13, 26, or 39 */

    /* Pre-computed tables */
    double    *hamming;          /* [frame_length] */
    double    *dct_matrix;       /* [num_cepstra * num_mel_filters] row-major */
    double    *lifter;           /* [num_cepstra] */
    double    *twiddle_real;     /* [fft_size/2] */
    double    *twiddle_imag;     /* [fft_size/2] */
    int       *bit_reversal;     /* [fft_size] */

    /* Sparse mel filterbank */
    SparseEntry **sparse_fb;     /* [num_mel_filters][...] */
    int          *sparse_fb_len; /* [num_mel_filters] */

    /* Per-frame working buffers (reused each frame) */
    double *fft_real;            /* [fft_size] */
    double *fft_imag;            /* [fft_size] */
    double *power_buf;           /* [num_bins]  */
    double *mel_buf;             /* [num_mel_filters] */
    double *cepstra_buf;         /* [num_cepstra] */
};

/* ── Internal helpers ─────────────────────────────────────────────────────── */

static double hz_to_mel(double hz) {
    return 2595.0 * log10(1.0 + hz / 700.0);
}
static double mel_to_hz(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

static int bit_reverse(int x, int log2n) {
    int r = 0;
    for (int i = 0; i < log2n; i++) {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    return r;
}

/* ── extractor creation ───────────────────────────────────────────────────── */
MFCCExtractor *mfcc_extractor_create(const MFCCConfig *cfg) {
    MFCCExtractor *ext = (MFCCExtractor *)calloc(1, sizeof(MFCCExtractor));
    if (!ext) return NULL;

    ext->cfg = *cfg;
    ext->frame_length = (int)(cfg->sample_rate * cfg->frame_length_ms / 1000.0);
    ext->frame_shift  = (int)(cfg->sample_rate * cfg->frame_shift_ms  / 1000.0);
    ext->num_bins     = cfg->fft_size / 2 + 1;

    /* Feature dim */
    int dim = cfg->num_cepstra;
    if (cfg->use_deltas)       dim *= 2;
    if (cfg->use_delta_deltas) dim = cfg->num_cepstra * 3;
    ext->feature_dim = dim;

    int N   = cfg->fft_size;
    int FL  = ext->frame_length;
    int NF  = cfg->num_mel_filters;
    int NC  = cfg->num_cepstra;
    int NB  = ext->num_bins;

    /* ── Hamming window ──────────────────────────────────────────────────── */
    ext->hamming = (double *)malloc((size_t)FL * sizeof(double));
    if (!ext->hamming) goto fail;
    for (int n = 0; n < FL; n++) {
        ext->hamming[n] = 0.54 - 0.46 * cos(2.0 * M_PI * n / (FL - 1));
    }

    /* ── Bit-reversal table ──────────────────────────────────────────────── */
    ext->bit_reversal = (int *)malloc((size_t)N * sizeof(int));
    if (!ext->bit_reversal) goto fail;
    int log2n = (int)round(log2((double)N));
    for (int i = 0; i < N; i++) {
        ext->bit_reversal[i] = bit_reverse(i, log2n);
    }

    /* ── Twiddle factors e^(-2πik/N) for k=0..N/2-1 ─────────────────────── */
    ext->twiddle_real = (double *)malloc((size_t)(N / 2) * sizeof(double));
    ext->twiddle_imag = (double *)malloc((size_t)(N / 2) * sizeof(double));
    if (!ext->twiddle_real || !ext->twiddle_imag) goto fail;
    for (int k = 0; k < N / 2; k++) {
        double angle = -2.0 * M_PI * k / N;
        ext->twiddle_real[k] = cos(angle);
        ext->twiddle_imag[k] = sin(angle);
    }

    /* ── Sparse mel filterbank ───────────────────────────────────────────── */
    double low_mel  = hz_to_mel(cfg->low_freq);
    double high_mel = hz_to_mel(cfg->high_freq);

    /* NF+2 mel-spaced points */
    double *mel_pts = (double *)malloc((size_t)(NF + 2) * sizeof(double));
    double *hz_pts  = (double *)malloc((size_t)(NF + 2) * sizeof(double));
    int    *bin_pts = (int    *)malloc((size_t)(NF + 2) * sizeof(int));
    if (!mel_pts || !hz_pts || !bin_pts) {
        free(mel_pts); free(hz_pts); free(bin_pts);
        goto fail;
    }
    for (int i = 0; i < NF + 2; i++) {
        mel_pts[i] = low_mel + (double)i * (high_mel - low_mel) / (NF + 1);
        hz_pts[i]  = mel_to_hz(mel_pts[i]);
        bin_pts[i] = (int)floor(hz_pts[i] / cfg->sample_rate * N);
        if (bin_pts[i] >= NB) bin_pts[i] = NB - 1;
    }
    free(mel_pts); free(hz_pts);

    ext->sparse_fb     = (SparseEntry **)calloc((size_t)NF, sizeof(SparseEntry *));
    ext->sparse_fb_len = (int          *)calloc((size_t)NF, sizeof(int));
    if (!ext->sparse_fb || !ext->sparse_fb_len) {
        free(bin_pts); goto fail;
    }

    /* Dense filterbank first, then convert to sparse */
    double *dense = (double *)calloc((size_t)NF * NB, sizeof(double));
    if (!dense) { free(bin_pts); goto fail; }

    for (int f = 0; f < NF; f++) {
        int left   = bin_pts[f];
        int center = bin_pts[f + 1];
        int right  = bin_pts[f + 2];
        for (int k = left; k <= center && k < NB; k++) {
            double denom = (double)(center - left) + 1e-10;
            dense[(size_t)f * NB + k] = (k - left) / denom;
        }
        for (int k = center; k <= right && k < NB; k++) {
            double denom = (double)(right - center) + 1e-10;
            dense[(size_t)f * NB + k] = (right - k) / denom;
        }
    }
    free(bin_pts);

    for (int f = 0; f < NF; f++) {
        /* Count non-zeros */
        int cnt = 0;
        for (int k = 0; k < NB; k++)
            if (dense[(size_t)f * NB + k] > 0.0) cnt++;
        ext->sparse_fb[f]     = (SparseEntry *)malloc((size_t)cnt * sizeof(SparseEntry));
        ext->sparse_fb_len[f] = cnt;
        if (!ext->sparse_fb[f] && cnt > 0) { free(dense); goto fail; }
        int idx = 0;
        for (int k = 0; k < NB; k++) {
            double w = dense[(size_t)f * NB + k];
            if (w > 0.0) {
                ext->sparse_fb[f][idx].bin    = k;
                ext->sparse_fb[f][idx].weight = w;
                idx++;
            }
        }
    }
    free(dense);

    /* ── DCT-II matrix ───────────────────────────────────────────────────── */
    ext->dct_matrix = (double *)malloc((size_t)NC * NF * sizeof(double));
    if (!ext->dct_matrix) goto fail;
    for (int k = 0; k < NC; k++) {
        for (int n = 0; n < NF; n++) {
            ext->dct_matrix[(size_t)k * NF + n] =
                cos(M_PI * k * (2 * n + 1) / (2.0 * NF));
        }
    }

    /* ── Cepstral lifter ─────────────────────────────────────────────────── */
    ext->lifter = (double *)malloc((size_t)NC * sizeof(double));
    if (!ext->lifter) goto fail;
    double L = cfg->cepstral_lifter;
    for (int n = 0; n < NC; n++) {
        ext->lifter[n] = 1.0 + (L / 2.0) * sin(M_PI * n / L);
    }

    /* ── Per-frame working buffers ───────────────────────────────────────── */
    ext->fft_real    = (double *)malloc((size_t)N  * sizeof(double));
    ext->fft_imag    = (double *)malloc((size_t)N  * sizeof(double));
    ext->power_buf   = (double *)malloc((size_t)NB * sizeof(double));
    ext->mel_buf     = (double *)malloc((size_t)NF * sizeof(double));
    ext->cepstra_buf = (double *)malloc((size_t)NC * sizeof(double));
    if (!ext->fft_real || !ext->fft_imag || !ext->power_buf ||
        !ext->mel_buf  || !ext->cepstra_buf) goto fail;

    return ext;

fail:
    mfcc_extractor_free(ext);
    return NULL;
}

/* ── extractor free ───────────────────────────────────────────────────────── */
void mfcc_extractor_free(MFCCExtractor *ext) {
    if (!ext) return;
    free(ext->hamming);
    free(ext->dct_matrix);
    free(ext->lifter);
    free(ext->twiddle_real);
    free(ext->twiddle_imag);
    free(ext->bit_reversal);
    if (ext->sparse_fb) {
        for (int f = 0; f < ext->cfg.num_mel_filters; f++)
            free(ext->sparse_fb[f]);
        free(ext->sparse_fb);
    }
    free(ext->sparse_fb_len);
    free(ext->fft_real);
    free(ext->fft_imag);
    free(ext->power_buf);
    free(ext->mel_buf);
    free(ext->cepstra_buf);
    free(ext);
}

int mfcc_num_frames(const MFCCExtractor *ext, int num_samples) {
    if (num_samples < ext->frame_length) return 0;
    return (num_samples - ext->frame_length) / ext->frame_shift + 1;
}

int mfcc_feature_dim(const MFCCExtractor *ext) {
    return ext->feature_dim;
}

/* ── In-place iterative FFT (Cooley-Tukey DIT radix-2) ───────────────────── */
static void fft_inplace(double *real, double *imag, int N,
                         const double *tw_real, const double *tw_imag) {
    int size = 2;
    while (size <= N) {
        int half = size >> 1;
        int step = N / size;
        for (int i = 0; i < N; i += size) {
            for (int k = 0; k < half; k++) {
                int tw_idx = k * step;
                double wr = tw_real[tw_idx];
                double wi = tw_imag[tw_idx];
                int j  = i + k;
                int j2 = j + half;
                double rj2 = real[j2], ij2 = imag[j2];
                double tr = wr * rj2 - wi * ij2;
                double ti = wr * ij2 + wi * rj2;
                real[j2] = real[j] - tr;
                imag[j2] = imag[j] - ti;
                real[j]  = real[j] + tr;
                imag[j]  = imag[j] + ti;
            }
        }
        size <<= 1;
    }
}

/* ── Process one frame: windowed samples → liftered cepstral ─────────────── */
static void process_frame(
    MFCCExtractor *ext,
    const double  *windowed,   /* [frame_length], already Hamming-applied */
    double        *out_cepstra /* [num_cepstra] */
) {
    const MFCCConfig *cfg = &ext->cfg;
    int N  = cfg->fft_size;
    int FL = ext->frame_length;
    int NB = ext->num_bins;
    int NF = cfg->num_mel_filters;
    int NC = cfg->num_cepstra;

    /* Bit-reversal permutation + zero-pad into FFT buffers */
    double *re = ext->fft_real;
    double *im = ext->fft_imag;
    for (int i = 0; i < N; i++) {
        int j = ext->bit_reversal[i];
        re[j] = (i < FL) ? windowed[i] : 0.0;
        im[j] = 0.0;
    }

    /* FFT */
    fft_inplace(re, im, N, ext->twiddle_real, ext->twiddle_imag);

    /* Power spectrum: P[k] = (re²+im²)/N */
    double inv_n = 1.0 / N;
    for (int k = 0; k < NB; k++) {
        ext->power_buf[k] = (re[k]*re[k] + im[k]*im[k]) * inv_n;
    }

    /* Sparse mel filterbank */
    for (int f = 0; f < NF; f++) {
        double sum = 0.0;
        const SparseEntry *se = ext->sparse_fb[f];
        int len = ext->sparse_fb_len[f];
        for (int i = 0; i < len; i++) {
            sum += se[i].weight * ext->power_buf[se[i].bin];
        }
        ext->mel_buf[f] = sum;
    }

    /* Log mel */
    for (int f = 0; f < NF; f++) {
        ext->mel_buf[f] = log(ext->mel_buf[f] + 1.0e-10);
    }

    /* DCT-II */
    const double *dct = ext->dct_matrix;
    for (int k = 0; k < NC; k++) {
        double sum = 0.0;
        const double *row = dct + (size_t)k * NF;
        int n = 0;
        for (; n + 3 < NF; n += 4) {
            sum += row[n]*ext->mel_buf[n] + row[n+1]*ext->mel_buf[n+1]
                 + row[n+2]*ext->mel_buf[n+2] + row[n+3]*ext->mel_buf[n+3];
        }
        for (; n < NF; n++) sum += row[n] * ext->mel_buf[n];
        out_cepstra[k] = sum * ext->lifter[k];
    }
}

/* ── Compute delta features (N=2 window) ─────────────────────────────────── */
static void compute_deltas(
    const double *feats,   /* [T * dim] */
    int T, int dim, int N,
    double *out_deltas     /* [T * dim] */
) {
    double denom = 0.0;
    for (int i = 1; i <= N; i++) denom += 2.0 * (double)(i * i);

    for (int t = 0; t < T; t++) {
        double *out = out_deltas + (size_t)t * dim;
        for (int d = 0; d < dim; d++) out[d] = 0.0;

        for (int i = 1; i <= N; i++) {
            int next = t + i < T ? t + i : T - 1;
            int prev = t - i >= 0 ? t - i : 0;
            const double *fn = feats + (size_t)next * dim;
            const double *fp = feats + (size_t)prev * dim;
            double coeff = (double)i / denom;
            int d = 0;
            for (; d + 3 < dim; d += 4) {
                out[d]   += coeff * (fn[d]   - fp[d]);
                out[d+1] += coeff * (fn[d+1] - fp[d+1]);
                out[d+2] += coeff * (fn[d+2] - fp[d+2]);
                out[d+3] += coeff * (fn[d+3] - fp[d+3]);
            }
            for (; d < dim; d++) out[d] += coeff * (fn[d] - fp[d]);
        }
    }
}

/* ── Apply CMVN over utterance ───────────────────────────────────────────── */
static void apply_cmvn(
    double *feats,   /* [T * dim], modified in place */
    int T, int dim,
    int normalize_variance
) {
    double *mean = (double *)calloc((size_t)dim, sizeof(double));
    if (!mean) return;

    /* Compute mean */
    for (int t = 0; t < T; t++) {
        const double *row = feats + (size_t)t * dim;
        for (int d = 0; d < dim; d++) mean[d] += row[d];
    }
    double inv_t = 1.0 / T;
    for (int d = 0; d < dim; d++) mean[d] *= inv_t;

    if (normalize_variance) {
        double *stddev = (double *)calloc((size_t)dim, sizeof(double));
        if (!stddev) { free(mean); return; }
        for (int t = 0; t < T; t++) {
            const double *row = feats + (size_t)t * dim;
            for (int d = 0; d < dim; d++) {
                double e = row[d] - mean[d];
                stddev[d] += e * e;
            }
        }
        for (int d = 0; d < dim; d++) {
            stddev[d] = sqrt(stddev[d] * inv_t + 1.0e-10);
        }
        for (int t = 0; t < T; t++) {
            double *row = feats + (size_t)t * dim;
            for (int d = 0; d < dim; d++) {
                row[d] = (row[d] - mean[d]) / stddev[d];
            }
        }
        free(stddev);
    } else {
        for (int t = 0; t < T; t++) {
            double *row = feats + (size_t)t * dim;
            for (int d = 0; d < dim; d++) row[d] -= mean[d];
        }
    }
    free(mean);
}

/* ── mfcc_extract_c ───────────────────────────────────────────────────────── */
int mfcc_extract_c(
    MFCCExtractor *ext,
    const short   *samples,
    int            num_samples,
    double        *out_features,
    int           *out_num_frames
) {
    const MFCCConfig *cfg = &ext->cfg;
    int FL  = ext->frame_length;
    int FS  = ext->frame_shift;
    int NC  = cfg->num_cepstra;
    int T   = mfcc_num_frames(ext, num_samples);

    *out_num_frames = 0;
    if (T <= 0) return 0;

    /* ── Pre-emphasis ──────────────────────────────────────────────────────
     * y[n] = x[n] - α * x[n-1] */
    double alpha = cfg->pre_emphasis;
    double *emphasized = (double *)malloc((size_t)num_samples * sizeof(double));
    if (!emphasized) return -1;

    emphasized[0] = (double)samples[0];
    for (int i = 1; i < num_samples; i++) {
        emphasized[i] = (double)samples[i] - alpha * (double)samples[i - 1];
    }

    /* ── Static cepstra: T × NC ──────────────────────────────────────────── */
    double *static_feats = (double *)malloc((size_t)T * NC * sizeof(double));
    if (!static_feats) { free(emphasized); return -1; }

    double *windowed = (double *)malloc((size_t)FL * sizeof(double));
    if (!windowed) { free(emphasized); free(static_feats); return -1; }

    for (int t = 0; t < T; t++) {
        const double *frame_start = emphasized + (size_t)t * FS;

        /* Hamming window */
        for (int n = 0; n < FL; n++) {
            windowed[n] = frame_start[n] * ext->hamming[n];
        }

        /* process_frame: FFT → mel → DCT → lifter */
        process_frame(ext, windowed, static_feats + (size_t)t * NC);
    }
    free(windowed);
    free(emphasized);

    /* ── CMVN ─────────────────────────────────────────────────────────────── */
    if (cfg->use_cmvn) {
        apply_cmvn(static_feats, T, NC, cfg->cmvn_normalize_variance);
    }

    /* ── Build final feature matrix ──────────────────────────────────────── */
    int feat_dim = ext->feature_dim;

    if (!cfg->use_deltas) {
        /* Just static: copy */
        memcpy(out_features, static_feats, (size_t)T * NC * sizeof(double));
    } else {
        double *deltas = (double *)malloc((size_t)T * NC * sizeof(double));
        if (!deltas) { free(static_feats); return -1; }
        compute_deltas(static_feats, T, NC, 2, deltas);

        if (!cfg->use_delta_deltas) {
            /* [static | delta] */
            for (int t = 0; t < T; t++) {
                double *out = out_features + (size_t)t * feat_dim;
                memcpy(out,      static_feats + (size_t)t * NC, NC * sizeof(double));
                memcpy(out + NC, deltas       + (size_t)t * NC, NC * sizeof(double));
            }
        } else {
            double *ddeltas = (double *)malloc((size_t)T * NC * sizeof(double));
            if (!ddeltas) { free(deltas); free(static_feats); return -1; }
            compute_deltas(deltas, T, NC, 2, ddeltas);

            /* [static | delta | delta-delta] = 39 dims */
            for (int t = 0; t < T; t++) {
                double *out = out_features + (size_t)t * feat_dim;
                memcpy(out,        static_feats + (size_t)t * NC, NC * sizeof(double));
                memcpy(out + NC,   deltas       + (size_t)t * NC, NC * sizeof(double));
                memcpy(out + 2*NC, ddeltas      + (size_t)t * NC, NC * sizeof(double));
            }
            free(ddeltas);
        }
        free(deltas);
    }

    free(static_feats);
    *out_num_frames = T;
    return 0;
}
