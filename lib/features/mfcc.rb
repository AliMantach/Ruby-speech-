# frozen_string_literal: true

# ============================================================================
# MFCC Feature Extraction — Pure Ruby Implementation
# ============================================================================
#
# Converts raw 16-bit PCM audio into MFCC (Mel-Frequency Cepstral Coefficient)
# feature vectors. This is the FIRST processing stage in the speech pipeline.
#
# Pipeline per frame:
#   raw samples → pre-emphasis → windowing → FFT → power spectrum
#   → mel filterbank → log → DCT → liftering → [delta] → [delta-delta]
#
# Parameters match PocketSphinx defaults (see config/default.yml):
#   - 25ms frames, 10ms shift
#   - 26 mel filters, 13 cepstral coefficients
#   - 512-point FFT
#   - Pre-emphasis 0.97
#   - Optional delta + delta-delta → 39-dim feature vector
#
# ============================================================================

module RubySpeech
  module Features
    class MFCC
      attr_reader :config

      # @param config [Hash] MFCC configuration from default.yml[:mfcc]
      def initialize(config = {})
        defaults = {
          sample_rate: 16000,
          frame_length_ms: 25.0,
          frame_shift_ms: 10.0,
          num_mel_filters: 26,
          num_cepstra: 13,
          fft_size: 512,
          low_freq: 0,
          high_freq: 8000,
          pre_emphasis: 0.97,
          cepstral_lifter: 22,
          use_deltas: true,
          use_delta_deltas: true,
          use_cmvn: true,
          cmvn_normalize_variance: true
        }
        @config = defaults.merge(config)

        # Pre-compute derived values
        @frame_length = (config_val(:sample_rate) * config_val(:frame_length_ms) / 1000.0).to_i  # 400
        @frame_shift  = (config_val(:sample_rate) * config_val(:frame_shift_ms)  / 1000.0).to_i  # 160
        @fft_size     = config_val(:fft_size)
        @num_filters  = config_val(:num_mel_filters)
        @num_cepstra  = config_val(:num_cepstra)

        # Pre-compute the Hamming window coefficients (computed once, reused per frame)
        @hamming = Array.new(@frame_length) { |n|
          0.54 - 0.46 * Math.cos(2.0 * Math::PI * n / (@frame_length - 1))
        }

        # Pre-compute the Mel filterbank matrix (sparse representation)
        @filterbank = build_mel_filterbank
        @sparse_filterbank = build_sparse_filterbank(@filterbank)

        # Pre-compute the DCT matrix
        @dct_matrix = build_dct_matrix

        # Pre-compute liftering coefficients
        @lifter = build_lifter

        # Pre-compute bit-reversal table for FFT
        @bit_reversal = build_bit_reversal_table(@fft_size)

        # Pre-compute twiddle factors for FFT
        build_twiddle_factors(@fft_size)

        # Pre-allocate working buffers for FFT (avoids GC pressure)
        @fft_real = Array.new(@fft_size, 0.0)
        @fft_imag = Array.new(@fft_size, 0.0)
        @fft_padded = Array.new(@fft_size, 0.0)
      end

      # ====================================================================
      # MAIN ENTRY POINT
      # Extract MFCC features from raw audio samples.
      #
      # Routes to native C when extension is loaded (full pipeline in C).
      # Falls back to pure Ruby pipeline otherwise.
      #
      # @param samples [Array<Integer>] raw 16-bit PCM samples (int16 values)
      # @return [Array<Array<Float>>] array of feature vectors, one per frame
      # ====================================================================
      def extract(samples)
        # ── Native C fast path ───────────────────────────────────────────
        if defined?(::RUBY_SPEECH_NATIVE) && ::RUBY_SPEECH_NATIVE
          return RubySpeech::Native.mfcc_extract(samples, @config)
        end

        extract_ruby(samples)
      end

      # Pure Ruby MFCC extraction (always available, no native dependency)
      def extract_ruby(samples)
        # Convert to float
        float_samples = samples.map(&:to_f)

        # Step 1: Pre-emphasis — boost high frequencies
        emphasized = pre_emphasis(float_samples)

        # Step 2: Framing — split into overlapping 25ms windows
        frames = frame_signal(emphasized)

        return [] if frames.empty?

        # Steps 3-7 per frame: window → FFT → power spectrum → mel → log → DCT → lifter
        mfcc_frames = frames.map { |frame| process_frame(frame) }

        # Step 8: CMVN — Cepstral Mean and Variance Normalization
        # Applied BEFORE deltas so that deltas are computed on normalized features.
        # Removes channel/microphone bias (mean) and gain variation (variance).
        if config_val(:use_cmvn)
          mfcc_frames = apply_cmvn(mfcc_frames)
        end

        # Step 9: Delta features (velocity of MFCCs over time)
        if config_val(:use_deltas)
          deltas = compute_deltas(mfcc_frames)

          if config_val(:use_delta_deltas)
            delta_deltas = compute_deltas(deltas)
            # Concatenate: [13 static + 13 delta + 13 delta-delta] = 39 dims
            mfcc_frames = mfcc_frames.each_with_index.map { |frame, i|
              frame + deltas[i] + delta_deltas[i]
            }
          else
            mfcc_frames = mfcc_frames.each_with_index.map { |frame, i|
              frame + deltas[i]
            }
          end
        end

        mfcc_frames
      end

      # Feature vector dimensionality
      def feature_dim
        dim = @num_cepstra
        dim *= 2 if config_val(:use_deltas)
        dim = @num_cepstra * 3 if config_val(:use_deltas) && config_val(:use_delta_deltas)
        dim
      end

      private

      def config_val(key)
        @config[key]
      end

      # ====================================================================
      # Step 1: Pre-emphasis filter
      # y[n] = x[n] - α * x[n-1]
      #
      # WHY: Speech has more energy at low frequencies. This filter boosts
      # high frequencies to flatten the spectrum, improving SNR for
      # higher formants and making GMM modeling more effective.
      # ====================================================================
      def pre_emphasis(samples)
        alpha = config_val(:pre_emphasis)
        len = samples.length
        result = Array.new(len)
        result[0] = samples[0]
        i = 1
        while i < len
          result[i] = samples[i] - alpha * samples[i - 1]
          i += 1
        end
        result
      end

      # ====================================================================
      # Step 2: Framing
      # Split signal into overlapping frames of 25ms with 10ms step
      #
      # WHY: Speech is non-stationary (changes over time), but can be
      # considered stationary over short windows (~25ms). Overlap ensures
      # we don't miss transitions between frames.
      #
      # At 16kHz: 25ms = 400 samples, 10ms = 160 samples
      # A 1-second signal produces ~100 frames
      # ====================================================================
      def frame_signal(samples)
        frames = []
        offset = 0
        while offset + @frame_length <= samples.length
          frames << samples[offset, @frame_length]
          offset += @frame_shift
        end
        frames
      end

      # ====================================================================
      # Steps 3-7: Process a single frame of audio
      # ====================================================================
      def process_frame(frame)
        # Step 3: Apply Hamming window
        windowed = apply_window(frame)

        # Step 4: FFT — convert time domain → frequency domain
        spectrum = fft(windowed)

        # Step 5: Power spectrum — |FFT|^2 / N
        power = power_spectrum(spectrum)

        # Step 6: Mel filterbank energies — apply triangular filters
        mel_energies = apply_mel_filterbank(power)

        # Step 7a: Log of mel energies
        log_mel = mel_energies.map { |e| Math.log(e + 1.0e-10) }

        # Step 7b: DCT — decorrelate the log mel energies → MFCC
        cepstra = apply_dct(log_mel)

        # Step 7c: Liftering — weight cepstral coefficients
        apply_lifter(cepstra)
      end

      # ====================================================================
      # Step 3: Hamming Window
      # w[n] = 0.54 - 0.46 * cos(2π * n / (N-1))
      #
      # WHY: Multiplying by a smooth window reduces "spectral leakage" —
      # artificial frequency components caused by the abrupt edges of
      # chopping the signal into frames. Without windowing, the FFT
      # would see sharp discontinuities at frame boundaries.
      # ====================================================================
      def apply_window(frame)
        len = frame.length
        result = Array.new(len)
        i = 0
        while i < len
          result[i] = frame[i] * @hamming[i]
          i += 1
        end
        result
      end

      # ====================================================================
      # Step 4: FFT (Fast Fourier Transform) — Iterative Cooley-Tukey Radix-2
      #
      # Converts from time domain to frequency domain.
      # Input:  400 real samples (zero-padded to 512)
      # Output: 512 complex values — magnitude at each frequency bin
      #
      # Frequency resolution: sample_rate / fft_size = 16000/512 = 31.25 Hz per bin
      #
      # WHY: We need to know WHICH frequencies are present in each frame.
      # The FFT tells us the energy at each frequency, which is what our
      # ears (and mel filterbank) care about.
      #
      # This uses an iterative in-place algorithm instead of recursive.
      # The recursive version creates massive temporary arrays at each level
      # of recursion (log2(512) = 9 levels), making it ~100x slower.
      # ====================================================================
      def fft(frame)
        n = @fft_size
        real = @fft_real
        imag = @fft_imag
        br = @bit_reversal
        fl = frame.length

        # Bit-reversal permutation with zero-pad (reuse pre-allocated buffers)
        i = 0
        while i < n
          j = br[i]
          real[j] = i < fl ? frame[i].to_f : 0.0
          imag[j] = 0.0
          i += 1
        end

        tw_r = @twiddle_real[n]
        tw_i = @twiddle_imag[n]

        # Butterfly stages
        size = 2
        while size <= n
          half = size >> 1
          step = n / size

          i = 0
          while i < n
            k = 0
            while k < half
              tw_idx = k * step
              wr = tw_r[tw_idx]
              wi = tw_i[tw_idx]

              j = i + k
              j2 = j + half

              rj2 = real[j2]
              ij2 = imag[j2]

              t_r = wr * rj2 - wi * ij2
              t_i = wr * ij2 + wi * rj2

              real[j2] = real[j] - t_r
              imag[j2] = imag[j] - t_i
              real[j]  = real[j] + t_r
              imag[j]  = imag[j] + t_i

              k += 1
            end
            i += size
          end

          size <<= 1
        end

        # Return as array of [real, imag] pairs
        Array.new(n) { |idx| [real[idx], imag[idx]] }
      end

      # Build bit-reversal lookup table (computed once at init)
      def build_bit_reversal_table(n)
        log2n = Math.log2(n).to_i
        Array.new(n) { |i|
          result = 0
          x = i
          log2n.times do
            result = (result << 1) | (x & 1)
            x >>= 1
          end
          result
        }
      end

      # Pre-compute twiddle factors (computed once at init)
      def build_twiddle_factors(n)
        @twiddle_real = {}
        @twiddle_imag = {}
        @twiddle_real[n] = Array.new(n / 2)
        @twiddle_imag[n] = Array.new(n / 2)
        (n / 2).times do |k|
          angle = -2.0 * Math::PI * k / n
          @twiddle_real[n][k] = Math.cos(angle)
          @twiddle_imag[n][k] = Math.sin(angle)
        end
      end

      # ====================================================================
      # Step 5: Power Spectrum
      # P[k] = (Re[k]^2 + Im[k]^2) / N
      #
      # We only need the first N/2 + 1 bins (the spectrum is symmetric for
      # real input). Each bin represents energy at frequency k * sample_rate / N.
      # ====================================================================
      def power_spectrum(fft_result)
        n = fft_result.length
        num_bins = n / 2 + 1
        inv_n = 1.0 / n
        result = Array.new(num_bins)
        k = 0
        while k < num_bins
          re, im = fft_result[k]
          result[k] = (re * re + im * im) * inv_n
          k += 1
        end
        result
      end

      # ====================================================================
      # Step 6: Mel Filterbank
      #
      # Apply 26 triangular filters spaced on the Mel scale to the power spectrum.
      #
      # The Mel scale approximates human hearing perception:
      #   - Humans distinguish low-frequency differences better than high-frequency
      #   - mel(f) = 2595 * log10(1 + f/700)
      #
      # Each triangular filter sums the energy in a frequency band.
      # Low frequencies get narrow filters (fine resolution).
      # High frequencies get wide filters (coarse resolution).
      #
      # Output: 26 energy values (one per filter)
      # ====================================================================
      def build_mel_filterbank
        low_freq  = config_val(:low_freq)
        high_freq = config_val(:high_freq)
        num_bins  = @fft_size / 2 + 1

        # Convert frequency range to Mel scale
        low_mel  = hz_to_mel(low_freq)
        high_mel = hz_to_mel(high_freq)

        # Create num_filters + 2 equally spaced points on Mel scale
        # (we need +2 for the edges of the first and last triangles)
        mel_points = Array.new(@num_filters + 2) { |i|
          low_mel + i * (high_mel - low_mel) / (@num_filters + 1)
        }

        # Convert back to Hz, then to FFT bin indices
        hz_points  = mel_points.map { |m| mel_to_hz(m) }
        bin_points = hz_points.map { |f|
          ((f / config_val(:sample_rate).to_f) * @fft_size).floor
        }

        # Build triangular filters
        filterbank = Array.new(@num_filters) { Array.new(num_bins, 0.0) }

        @num_filters.times do |i|
          left   = bin_points[i]
          center = bin_points[i + 1]
          right  = bin_points[i + 2]

          # Rising slope: left → center
          (left..center).each do |k|
            next if k < 0 || k >= num_bins
            filterbank[i][k] = (k - left).to_f / (center - left + 1e-10)
          end

          # Falling slope: center → right
          (center..right).each do |k|
            next if k < 0 || k >= num_bins
            filterbank[i][k] = (right - k).to_f / (right - center + 1e-10)
          end
        end

        filterbank
      end

      # Sparse mel filterbank: only multiply non-zero weights
      # Original dense version iterates all 257 bins per filter × 26 filters = 6,682 muls
      # Sparse version only does ~3-15 muls per filter (triangular shape) = ~200 muls total
      def build_sparse_filterbank(dense)
        dense.map do |filt|
          sparse = []
          filt.each_with_index do |weight, k|
            sparse << [k, weight] if weight > 0.0
          end
          sparse
        end
      end

      def apply_mel_filterbank(power_spectrum)
        @sparse_filterbank.map { |sparse_filt|
          sum = 0.0
          sparse_filt.each { |k, weight| sum += weight * power_spectrum[k] }
          sum
        }
      end

      # ====================================================================
      # Step 7b: DCT (Discrete Cosine Transform)
      #
      # Converts 26 log-mel energies → 13 cepstral coefficients.
      #
      # WHY:
      # 1. Decorrelation: Mel filter outputs are correlated (overlapping filters).
      #    DCT removes this correlation → better for diagonal-covariance GMMs.
      # 2. Compression: Most information is in the first 13 of 26 coefficients.
      #    Discarding the rest removes fine spectral detail (noise).
      # ====================================================================
      def build_dct_matrix
        # DCT-II matrix: dct[k][n] = cos(π * k * (2n + 1) / (2 * N))
        Array.new(@num_cepstra) { |k|
          Array.new(@num_filters) { |n|
            Math.cos(Math::PI * k * (2 * n + 1) / (2.0 * @num_filters))
          }
        }
      end

      def apply_dct(log_mel_energies)
        @dct_matrix.map { |row|
          sum = 0.0
          i = 0
          while i < @num_filters
            sum += row[i] * log_mel_energies[i]
            i += 1
          end
          sum
        }
      end

      # ====================================================================
      # Step 7c: Cepstral Liftering
      # L[n] = 1 + (D/2) * sin(π * n / D)
      #
      # WHY: Higher-order cepstra have smaller values. Liftering scales them
      # up so all coefficients contribute more equally to distance metrics.
      # ====================================================================
      def build_lifter
        d = config_val(:cepstral_lifter)
        Array.new(@num_cepstra) { |n|
          1.0 + (d / 2.0) * Math.sin(Math::PI * n / d.to_f)
        }
      end

      def apply_lifter(cepstra)
        result = Array.new(@num_cepstra)
        i = 0
        while i < @num_cepstra
          result[i] = cepstra[i] * @lifter[i]
          i += 1
        end
        result
      end

      # ====================================================================
      # Step 8: CMVN — Cepstral Mean and Variance Normalization
      #
      # For each cepstral dimension d across all T frames in the utterance:
      #   mean_d   = (1/T) * Σ c_d[t]
      #   var_d    = (1/T) * Σ (c_d[t] - mean_d)^2
      #   c_d'[t]  = (c_d[t] - mean_d) / sqrt(var_d)
      #
      # WHY: Different microphones, rooms, and speakers introduce a constant
      # offset (channel bias) and scaling (gain) to the cepstral features.
      # Mean normalization removes the offset; variance normalization removes
      # the scaling. This makes the features speaker/channel-independent,
      # which is critical for a model trained on one set of recordings to
      # work on another. This is standard in CMU Sphinx, Kaldi, and HTK.
      # ====================================================================
      def apply_cmvn(frames)
        return frames if frames.empty?

        num_frames = frames.length
        dim = frames.first.length

        # Compute per-dimension mean
        means = Array.new(dim, 0.0)
        frames.each do |frame|
          dim.times { |d| means[d] += frame[d] }
        end
        means.map! { |s| s / num_frames }

        if config_val(:cmvn_normalize_variance)
          # Compute per-dimension variance
          variances = Array.new(dim, 0.0)
          frames.each do |frame|
            dim.times { |d| variances[d] += (frame[d] - means[d]) ** 2 }
          end
          variances.map! { |s| s / num_frames }

          # Normalize: subtract mean, divide by std dev
          # Floor variance to avoid division by zero
          std_devs = variances.map { |v| Math.sqrt([v, 1.0e-10].max) }

          frames.map do |frame|
            frame.each_with_index.map { |val, d| (val - means[d]) / std_devs[d] }
          end
        else
          # Mean-only normalization
          frames.map do |frame|
            frame.each_with_index.map { |val, d| val - means[d] }
          end
        end
      end

      # ====================================================================
      # Step 9: Delta (Differential) Features
      #
      # Δc[t] = Σ(n=1..N) n * (c[t+n] - c[t-n]) / (2 * Σ(n=1..N) n^2)
      #
      # WHY: Static MFCCs capture a snapshot of the spectrum at one instant.
      # Deltas capture how features CHANGE over time — essentially the
      # velocity of spectral change. This is crucial because speech is
      # dynamic (e.g., transitions between phonemes carry information).
      # Delta-deltas capture acceleration.
      #
      # Window width N=2 is standard (uses 2 frames on each side).
      # ====================================================================
      def compute_deltas(features, n = 2)
        num_frames = features.length
        dim = features.first.length
        denominator = 2.0 * (1..n).sum { |i| i * i }

        features.each_with_index.map { |_frame, t|
          Array.new(dim) { |d|
            numerator = (1..n).sum { |i|
              prev_idx = [t - i, 0].max
              next_idx = [t + i, num_frames - 1].min
              i * (features[next_idx][d] - features[prev_idx][d])
            }
            numerator / denominator
          }
        }
      end

      # ====================================================================
      # Mel scale conversion
      # mel(f) = 2595 * log10(1 + f/700)  — O'Shaughnessy formula
      # ====================================================================
      def hz_to_mel(hz)
        2595.0 * Math.log10(1.0 + hz / 700.0)
      end

      def mel_to_hz(mel)
        700.0 * (10.0 ** (mel / 2595.0) - 1.0)
      end
    end
  end
end
