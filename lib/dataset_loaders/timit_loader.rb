# frozen_string_literal: true

# ============================================================================
# TIMIT Dataset Loader
# ============================================================================
#
# Loads the TIMIT Acoustic-Phonetic Continuous Speech Corpus.
#
# TIMIT is smaller than LibriSpeech but has:
#   - Phone-level alignments (not just word-level)
#   - 630 speakers, 10 sentences each
#   - 61 phonemes (can be mapped to 39 for CMU dict compatibility)
#
# Expected directory structure:
#   datasets/timit/
#     TRAIN/
#       DR1/                         ← dialect region
#         FCJF0/                     ← speaker ID
#           SA1.WAV                  ← audio file (NIST SPHERE format)
#           SA1.TXT                  ← sentence transcription
#           SA1.WRD                  ← word-level alignments
#           SA1.PHN                  ← phone-level alignments
#           ...
#     TEST/
#       ...
#
# PHN file format (phone alignments):
#   0 3050 h#          ← start_sample end_sample phone
#   3050 4559 sh
#   4559 5723 ix
#   ...
#
# TXT file format:
#   0 46797 She had your dark suit in greasy wash water all year.
#
# Download: https://catalog.ldc.upenn.edu/LDC93S1 (requires license)
# ============================================================================

module RubySpeech
  module DatasetLoaders
    class TIMIT
      attr_reader :base_path, :utterances

      # TIMIT uses 61 phones. This maps them to the 39-phone CMU set.
      PHONE_MAP_61_TO_39 = {
        'aa' => 'AA', 'ae' => 'AE', 'ah' => 'AH', 'ao' => 'AO',
        'aw' => 'AW', 'ax' => 'AH', 'ax-h' => 'AH', 'axr' => 'ER',
        'ay' => 'AY', 'b' => 'B', 'bcl' => 'SIL', 'ch' => 'CH',
        'd' => 'D', 'dcl' => 'SIL', 'dh' => 'DH', 'dx' => 'DX',
        'eh' => 'EH', 'el' => 'L', 'em' => 'M', 'en' => 'N',
        'eng' => 'NG', 'epi' => 'SIL', 'er' => 'ER', 'ey' => 'EY',
        'f' => 'F', 'g' => 'G', 'gcl' => 'SIL', 'h#' => 'SIL',
        'hh' => 'HH', 'hv' => 'HH', 'ih' => 'IH', 'ix' => 'IH',
        'iy' => 'IY', 'jh' => 'JH', 'k' => 'K', 'kcl' => 'SIL',
        'l' => 'L', 'm' => 'M', 'n' => 'N', 'ng' => 'NG',
        'nx' => 'N', 'ow' => 'OW', 'oy' => 'OY', 'p' => 'P',
        'pau' => 'SIL', 'pcl' => 'SIL', 'q' => 'SIL', 'r' => 'R',
        's' => 'S', 'sh' => 'SH', 't' => 'T', 'tcl' => 'SIL',
        'th' => 'TH', 'uh' => 'UH', 'uw' => 'UW', 'ux' => 'UW',
        'v' => 'V', 'w' => 'W', 'y' => 'Y', 'z' => 'Z', 'zh' => 'ZH'
      }.freeze

      # @param base_path [String] path to TIMIT root directory
      # @param subsets [Array<String>] which subsets to load: ["TRAIN"], ["TEST"], or both
      def initialize(base_path, subsets: ["TRAIN"])
        @base_path = base_path
        @subsets = subsets
        @utterances = []
      end

      # ====================================================================
      # Load all utterances
      # @param max_utterances [Integer, nil] limit count
      # @return [Array<Hash>] utterances with phone-level alignments
      # ====================================================================
      def load(max_utterances: nil)
        RubySpeech.logger.info "Loading TIMIT dataset from #{@base_path}..."

        @subsets.each do |subset|
          subset_path = File.join(@base_path, subset)
          unless Dir.exist?(subset_path)
            RubySpeech.logger.warn "  Subset not found: #{subset_path}"
            next
          end

          load_subset(subset_path, subset)
          break if max_utterances && @utterances.length >= max_utterances
        end

        @utterances = @utterances.first(max_utterances) if max_utterances
        RubySpeech.logger.info "  Loaded #{@utterances.length} TIMIT utterances"
        @utterances
      end

      # ====================================================================
      # Iterate over utterances yielding training data with pre-aligned phones
      #
      # TIMIT advantage: we have GROUND-TRUTH phone alignments (.PHN files)
      # so we don't need forced alignment during early training iterations.
      #
      # @param mfcc_extractor [Features::MFCC] feature extractor
      # @yield [Hash] { features:, phones:, phone_alignments: }
      # ====================================================================
      def each_training_sample(mfcc_extractor)
        @utterances.each_with_index do |utt, idx|
          begin
            # Load audio
            samples = load_timit_audio(utt[:audio_path])
            next if samples.nil? || samples.empty?

            # Extract MFCC features
            features = mfcc_extractor.extract(samples)
            next if features.empty?

            # Load phone alignments and map to CMU phoneme set
            phones, frame_alignment = load_phone_alignment(
              utt[:phn_path], samples.length, features.length
            )
            next if phones.nil?

            yield({
              id: utt[:id],
              features: features,
              phones: phones,
              phone_alignments: frame_alignment,
              transcript: utt[:transcript]
            })

            if (idx + 1) % 200 == 0
              RubySpeech.logger.info "  Processed #{idx + 1}/#{@utterances.length} TIMIT utterances"
            end
          rescue StandardError => e
            RubySpeech.logger.warn "  Error processing #{utt[:id]}: #{e.message}"
            next
          end
        end
      end

      private

      def load_subset(subset_path, subset_name)
        # Find all .PHN files (guaranteed to exist for each utterance)
        phn_files = Dir.glob(File.join(subset_path, '**', '*.PHN'))
        # Also try lowercase
        phn_files += Dir.glob(File.join(subset_path, '**', '*.phn'))
        phn_files.uniq!

        phn_files.each do |phn_path|
          base = phn_path.sub(/\.PHN$/i, '')
          dir = File.dirname(phn_path)
          basename = File.basename(base)

          # Find corresponding files
          wav_path = find_file(base, ['.WAV', '.wav'])
          txt_path = find_file(base, ['.TXT', '.txt'])

          next unless wav_path

          # Read transcription
          transcript = ""
          if txt_path && File.exist?(txt_path)
            line = File.readlines(txt_path).first&.strip
            if line
              parts = line.split(' ', 3)
              transcript = parts[2] if parts.length >= 3
            end
          end

          # Extract speaker ID from path
          speaker = File.basename(File.dirname(phn_path))

          @utterances << {
            id: "#{subset_name}_#{speaker}_#{basename}",
            audio_path: wav_path,
            phn_path: phn_path,
            transcript: transcript,
            speaker: speaker,
            subset: subset_name
          }
        end
      end

      def find_file(base, extensions)
        extensions.each do |ext|
          path = "#{base}#{ext}"
          return path if File.exist?(path)
        end
        nil
      end

      # Load TIMIT audio (NIST SPHERE format or WAV)
      def load_timit_audio(audio_path)
        # Try reading as standard WAV/PCM first
        # TIMIT original format is NIST SPHERE — may need conversion via sox
        begin
          LibriSpeech.load_audio(audio_path, sample_rate: 16000)
        rescue StandardError
          # Fallback: try sox for SPHERE format
          require 'tempfile'
          tmpfile = Tempfile.new(['timit', '.raw'])
          tmpfile.close
          cmd = "sox \"#{audio_path}\" -t raw -e signed -b 16 -r 16000 -c 1 \"#{tmpfile.path}\" 2>/dev/null"
          system(cmd)

          if File.exist?(tmpfile.path) && File.size(tmpfile.path) > 0
            samples = File.binread(tmpfile.path).unpack('s<*')
          else
            samples = nil
          end
          tmpfile.unlink
          samples
        end
      end

      # Load phone alignment from .PHN file and convert to frame-level alignment
      def load_phone_alignment(phn_path, num_samples, num_frames)
        return nil, nil unless phn_path && File.exist?(phn_path)

        # Parse PHN file: each line is "start_sample end_sample phone"
        segments = []
        File.readlines(phn_path).each do |line|
          parts = line.strip.split
          next if parts.length < 3
          start_sample = parts[0].to_i
          end_sample   = parts[1].to_i
          phone        = parts[2].downcase

          # Map TIMIT phone to CMU phone set
          mapped = PHONE_MAP_61_TO_39[phone] || "SIL"
          segments << { start: start_sample, stop: end_sample, phone: mapped }
        end

        return nil, nil if segments.empty?

        # Convert sample-level alignment to frame-level alignment
        # Frame t corresponds to samples [t * frame_shift, t * frame_shift + frame_length)
        frame_shift  = 160   # 10ms at 16kHz
        phones = segments.map { |s| s[:phone] }.uniq

        frame_alignment = Array.new(num_frames) do |t|
          sample_center = t * frame_shift + 200  # center of 25ms frame
          seg = segments.find { |s| sample_center >= s[:start] && sample_center < s[:stop] }
          seg ? seg[:phone] : "SIL"
        end

        # Build phone sequence (ordered, with possible repetitions collapsed)
        phone_sequence = []
        frame_alignment.each do |phone|
          phone_sequence << phone if phone_sequence.empty? || phone_sequence.last != phone
        end

        [phone_sequence, frame_alignment]
      end
    end
  end
end
