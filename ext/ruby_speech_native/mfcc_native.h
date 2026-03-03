#ifndef MFCC_NATIVE_H
#define MFCC_NATIVE_H

/* ============================================================================
 * mfcc_native.h — Full MFCC feature extraction pipeline in C
 *
 * Converts raw int16 PCM samples to 39-dim MFCC feature vectors:
 *   pre-emphasis → framing → Hamming → FFT → power → mel → log → DCT
 *   → liftering → CMVN → deltas → delta-deltas
 *
 * The MFCC extractor is created once (pre-computes filterbank, DCT matrix,
 * twiddle factors, etc.) and reused across all utterances.
 * ============================================================================ */

#include <stddef.h>

/* Configuration — mirrors config/default.yml */
typedef struct {
    int    sample_rate;           /* 16000 */
    double frame_length_ms;       /* 25.0  */
    double frame_shift_ms;        /* 10.0  */
    int    num_mel_filters;       /* 26    */
    int    num_cepstra;           /* 13    */
    int    fft_size;              /* 512   */
    double low_freq;              /* 0     */
    double high_freq;             /* 8000  */
    double pre_emphasis;          /* 0.97  */
    double cepstral_lifter;       /* 22    */
    int    use_deltas;            /* 1     */
    int    use_delta_deltas;      /* 1     */
    int    use_cmvn;              /* 1     */
    int    cmvn_normalize_variance; /* 1   */
} MFCCConfig;

/* Opaque MFCC extractor handle */
typedef struct MFCCExtractor MFCCExtractor;

/* Create extractor (pre-computes filter tables).
 * Returns NULL on allocation failure. */
MFCCExtractor *mfcc_extractor_create(const MFCCConfig *cfg);

/* Free extractor */
void mfcc_extractor_free(MFCCExtractor *ext);

/* Extract MFCC features from raw int16 samples.
 *
 * samples     — int16 PCM array (length num_samples)
 * num_samples — number of samples
 * out_features — caller-allocated [num_frames * feature_dim] row-major
 * out_num_frames — number of frames written
 *
 * Call mfcc_num_frames() first to compute output size.
 * Returns 0 on success, -1 on error.
 */
int mfcc_extract_c(
    MFCCExtractor *ext,
    const short   *samples,
    int            num_samples,
    double        *out_features,
    int           *out_num_frames
);

/* Predict number of output frames for a given input length */
int mfcc_num_frames(const MFCCExtractor *ext, int num_samples);

/* Feature vector dimensionality for this config */
int mfcc_feature_dim(const MFCCExtractor *ext);

#endif /* MFCC_NATIVE_H */
