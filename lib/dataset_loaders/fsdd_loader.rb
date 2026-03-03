# frozen_string_literal: true

# ============================================================================
# FSDD Loader — Free Spoken Digit Dataset
# ============================================================================
# https://github.com/Jakobovski/free-spoken-digit-dataset
#
# Structure: recordings/{digit}_{speaker}_{index}.wav
# 8 kHz WAV files, isolated single digits (0-9)
# 6 speakers: jackson, nicolas, theo, yweweler, george, lucas
#
# Returns an array of { id:, path:, transcript:, speaker:, digit: }
# ============================================================================

module RubySpeech
  module DatasetLoaders
    class FSDDLoader
      DIGIT_WORDS = %w[ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE].freeze

      # Phoneme sequences for each digit (ARPAbet, matching CMU dict)
      DIGIT_PHONES = {
        'ZERO'  => %w[Z IH R OW],
        'ONE'   => %w[W AH N],
        'TWO'   => %w[T UW],
        'THREE' => %w[TH R IY],
        'FOUR'  => %w[F AO R],
        'FIVE'  => %w[F AY V],
        'SIX'   => %w[S IH K S],
        'SEVEN' => %w[S EH V AH N],
        'EIGHT' => %w[EY T],
        'NINE'  => %w[N AY N]
      }.freeze

      attr_reader :base_dir, :utterances

      def initialize(base_dir)
        @base_dir = base_dir
        @recordings_dir = File.join(base_dir, 'recordings')
        @utterances = []
      end

      # Load all utterances, optionally filtering by speaker
      # @param speakers [Array<String>, nil] filter to specific speakers
      # @param max [Integer] max utterances (0 = all)
      # @return [Array<Hash>]
      def load(speakers: nil, max: 0)
        wav_files = Dir.glob(File.join(@recordings_dir, '*.wav')).sort

        @utterances = wav_files.filter_map do |path|
          fname = File.basename(path, '.wav')
          parts = fname.split('_')
          next unless parts.length >= 3

          digit   = parts[0].to_i
          speaker = parts[1]
          index   = parts[2].to_i

          next if speakers && !speakers.include?(speaker)

          {
            id: fname,
            path: path,
            transcript: DIGIT_WORDS[digit],
            phones: DIGIT_PHONES[DIGIT_WORDS[digit]],
            speaker: speaker,
            digit: digit,
            index: index
          }
        end

        @utterances = @utterances.first(max) if max > 0
        @utterances
      end

      # Split into train/test by index (indices 0-39 train, 40-49 test)
      # Each speaker has 50 recordings per digit
      def split_train_test(train_ratio: 0.8)
        split_at = (train_ratio * 50).to_i
        train = []
        test  = []
        @utterances.each do |utt|
          if utt[:index] < split_at
            train << utt
          else
            test << utt
          end
        end
        [train, test]
      end

      # Get unique speakers
      def speakers
        @utterances.map { |u| u[:speaker] }.uniq
      end

      # Get the digit pronunciation dictionary
      def dictionary
        DIGIT_PHONES
      end

      # Get all unique phones used
      def phone_list
        DIGIT_PHONES.values.flatten.uniq.sort
      end
    end
  end
end
