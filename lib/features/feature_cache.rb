# frozen_string_literal: true

# ============================================================================
# Feature Cache — Load pre-extracted MFCC features from disk
# ============================================================================
#
# Instead of re-extracting features from audio on every training run,
# this loads pre-computed features saved by bin/extract_features.rb.
#
# Binary .feat format:
#   [num_frames: uint32] [dim: uint32]
#   [frames: num_frames * dim float64s (little-endian)]
#
# Transcripts are stored in manifest.json, not in .feat files.
# Phone mapping is done at training time using the dictionary.
#
# Usage:
#   cache = FeatureCache.new('data/features')
#   cache.each { |sample| puts sample[:transcript] }
#
# ============================================================================

require 'json'

module RubySpeech
  module Features
    class FeatureCache
      attr_reader :manifest, :feature_dir, :feature_dim

      # @param feature_dir [String] directory containing manifest.json + .feat files
      def initialize(feature_dir)
        @feature_dir = feature_dir
        manifest_path = File.join(feature_dir, 'manifest.json')

        unless File.exist?(manifest_path)
          raise "Feature cache not found at #{manifest_path}. " \
                "Run `ruby bin/extract_features.rb` first."
        end

        @manifest = JSON.parse(File.read(manifest_path), symbolize_names: true)
        @feature_dim = @manifest[:feature_dim]

        RubySpeech.logger.info "Feature cache: #{@manifest[:utterances].length} utterances, " \
                               "dim=#{@feature_dim}"
      end

      # Number of cached utterances
      def size
        @manifest[:utterances].length
      end

      # ====================================================================
      # Load all utterances into memory
      #
      # @param max_utterances [Integer, nil] limit count
      # @return [Array<Hash>] array of { features:, id:, transcript:, speaker: }
      # ====================================================================
      def load_all(max_utterances: nil)
        entries = @manifest[:utterances]
        entries = entries.first(max_utterances) if max_utterances

        data = []
        t0 = Process.clock_gettime(Process::CLOCK_MONOTONIC)

        entries.each_with_index do |entry, idx|
          feat_path = File.join(@feature_dir, entry[:feat_file])
          unless File.exist?(feat_path)
            RubySpeech.logger.warn "  Missing feature file: #{feat_path}"
            next
          end

          features = load_feature_file(feat_path)
          data << {
            id: entry[:id],
            feat_path: feat_path,
            features: features,
            transcript: entry[:transcript],
            speaker: entry[:speaker]
          }

          if (idx + 1) % 1000 == 0
            elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
            rate = (idx + 1) / elapsed
            RubySpeech.logger.info "  Loaded #{idx + 1}/#{entries.length} " \
                                   "(#{rate.round(0)} utt/s)"
          end
        end

        elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - t0
        RubySpeech.logger.info "  Loaded #{data.length} utterances from cache in #{elapsed.round(2)}s"
        data
      end

      # ====================================================================
      # Iterate over utterances one at a time (memory-efficient)
      #
      # @param max_utterances [Integer, nil] limit count
      # @yield [Hash] { features:, id:, transcript:, speaker: }
      # ====================================================================
      def each(max_utterances: nil)
        entries = @manifest[:utterances]
        entries = entries.first(max_utterances) if max_utterances

        entries.each do |entry|
          feat_path = File.join(@feature_dir, entry[:feat_file])
          next unless File.exist?(feat_path)

          features = load_feature_file(feat_path)
          yield({
            id: entry[:id],
            features: features,
            transcript: entry[:transcript],
            speaker: entry[:speaker]
          })
        end
      end

      private

      # Read a binary .feat file
      def load_feature_file(path)
        data = File.binread(path)

        # Read header: num_frames, dim (2 × uint32)
        num_frames, dim = data[0, 8].unpack('VV')

        # Read feature frames (float64 little-endian)
        raw_floats = data[8, num_frames * dim * 8].unpack('E*')

        Array.new(num_frames) do |i|
          raw_floats[i * dim, dim]
        end
      end
    end
  end
end
