# frozen_string_literal: true

# ============================================================================
# AN4 Loader — CMU Alphanumeric Dataset
# ============================================================================
# https://github.com/cmusphinx/an4
#
# Connected speech: spelled names, addresses, digits, commands
# ~948 train + 130 test utterances, ~130-word vocabulary
# WAV 16kHz, mono, PCM s16le
#
# Transcription format:
#   Train: <s> WORD WORD ... </s> (utterance-id)
#   Test:  WORD WORD ... (utterance-id)
# ============================================================================

module RubySpeech
  module DatasetLoaders
    class AN4Loader
      attr_reader :base_dir, :train_utts, :test_utts, :dictionary

      def initialize(base_dir)
        @base_dir = base_dir
        @train_utts = []
        @test_utts  = []
        @dictionary = {}
      end

      def load
        load_dictionary
        @train_utts = load_split('an4_clstk', 'an4_train.transcription', train_format: true)
        @test_utts  = load_split('an4test_clstk', 'an4_test.transcription', train_format: false)
        RubySpeech.logger.info "AN4: #{@train_utts.size} train, #{@test_utts.size} test, #{@dictionary.size} dict entries"
        [@train_utts, @test_utts]
      end

      # All unique phones across the dictionary
      def phone_list
        phones = @dictionary.values.flatten.uniq.sort
        phones << 'SIL' unless phones.include?('SIL')
        phones
      end

      private

      def load_dictionary
        dict_path = File.join(@base_dir, 'etc', 'an4.dic')
        File.readlines(dict_path).each do |line|
          line = line.strip
          next if line.empty? || line.start_with?('#')
          parts = line.split(/\s+/)
          word = parts[0]
          # Skip alternate pronunciations like A(2)
          base_word = word.sub(/\(\d+\)$/, '')
          phones = parts[1..]
          # Store first pronunciation only
          @dictionary[base_word] ||= phones
        end
        # Add SIL for silence
        @dictionary['SIL'] = ['SIL']
      end

      def load_split(wav_subdir, trans_file, train_format:)
        trans_path = File.join(@base_dir, 'etc', trans_file)
        wav_base   = File.join(@base_dir, 'wav', wav_subdir)
        utterances = []

        File.readlines(trans_path).each do |line|
          line = line.strip
          next if line.empty?

          if train_format
            # Format: <s> WORD WORD ... </s> (utterance-id)
            match = line.match(/^<s>\s+(.*?)\s+<\/s>\s+\((.+)\)$/)
            next unless match
            transcript = match[1].strip
            utt_id     = match[2].strip
          else
            # Format: WORD WORD ... (utterance-id)
            match = line.match(/^(.*?)\s+\((.+)\)$/)
            next unless match
            transcript = match[1].strip
            utt_id     = match[2].strip
          end

          # Find WAV file: utt_id format is "an251-fash-b" → wav_subdir/fash/an251-fash-b.wav
          parts = utt_id.split('-')
          speaker_dir = parts[1] if parts.length >= 2
          wav_path = File.join(wav_base, speaker_dir.to_s, "#{utt_id}.wav")
          next unless File.exist?(wav_path)

          # Map words to phones
          words = transcript.split
          phones = []
          all_found = true
          words.each do |w|
            if @dictionary[w]
              phones.concat(@dictionary[w])
            else
              all_found = false
              break
            end
          end
          next unless all_found

          utterances << {
            id: utt_id,
            path: wav_path,
            transcript: transcript,
            words: words,
            phones: phones,
            speaker: speaker_dir
          }
        end

        utterances
      end
    end
  end
end
