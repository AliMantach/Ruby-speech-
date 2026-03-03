# frozen_string_literal: true

# ============================================================================
# LibriSpeech Dataset Loader
# ============================================================================
#
# Loads the LibriSpeech ASR corpus for acoustic model training.
#
# Expected directory structure (standard LibriSpeech layout):
#   datasets/librispeech/
#     train-clean-100/
#       19/                          ← speaker ID
#         198/                       ← chapter ID
#           19-198.trans.txt          ← transcriptions file
#           19-198-0000.flac          ← audio file
#           19-198-0001.flac
#           ...
#     train-clean-360/
#       ...
#     dev-clean/
#       ...
#     test-clean/
#       ...
#
# Each .trans.txt file has lines like:
#   19-198-0000 HE HOPED THERE WOULD BE STEW FOR DINNER
#   19-198-0001 STUFF IT INTO YOU HIS BELLY COUNSELLED HIM
#
# Audio files are FLAC (16kHz, 16-bit, mono).
# We convert to raw PCM samples for MFCC extraction.
#
# Download from: https://www.openslr.org/12/
# ============================================================================

module RubySpeech
  module DatasetLoaders
    class LibriSpeech
      attr_reader :base_path, :utterances

      # @param base_path [String] path to LibriSpeech root directory
      # @param subsets [Array<String>] which subsets to load
      #   e.g., ["train-clean-100", "train-clean-360"]
      def initialize(base_path, subsets: ["train-clean-100"])
        @base_path = base_path
        @subsets = subsets
        @utterances = []
      end

      # ====================================================================
      # Load all utterances from the specified subsets
      #
      # @param max_utterances [Integer, nil] limit number of utterances (nil = all)
      # @return [Array<Hash>] array of { id:, audio_path:, transcript:, speaker: }
      # ====================================================================
      def load(max_utterances: nil)
        RubySpeech.logger.info "Loading LibriSpeech dataset from #{@base_path}..."

        @subsets.each do |subset|
          subset_path = File.join(@base_path, subset)
          unless Dir.exist?(subset_path)
            RubySpeech.logger.warn "  Subset directory not found: #{subset_path}"
            RubySpeech.logger.info "  Download it from: https://www.openslr.org/12/"
            next
          end

          load_subset(subset_path, subset)
          break if max_utterances && @utterances.length >= max_utterances
        end

        @utterances = @utterances.first(max_utterances) if max_utterances
        RubySpeech.logger.info "  Loaded #{@utterances.length} utterances"
        @utterances
      end

      # ====================================================================
      # Load audio samples from a FLAC file (requires 'ffmpeg' or 'sox')
      #
      # Converts FLAC → raw 16-bit PCM samples
      #
      # @param audio_path [String] path to .flac file
      # @param sample_rate [Integer] target sample rate (default 16000)
      # @return [Array<Integer>] array of int16 samples
      # ====================================================================
      def self.load_audio(audio_path, sample_rate: 16000)
        unless File.exist?(audio_path)
          raise "Audio file not found: #{audio_path}"
        end

        ext = File.extname(audio_path).downcase

        case ext
        when '.flac', '.wav', '.mp3', '.ogg'
          load_audio_with_ffmpeg(audio_path, sample_rate)
        when '.raw', '.pcm'
          load_raw_audio(audio_path)
        else
          raise "Unsupported audio format: #{ext}"
        end
      end

      # ====================================================================
      # Iterate over utterances yielding { features:, phones: } for training
      #
      # @param mfcc_extractor [Features::MFCC] feature extractor instance
      # @param dictionary [Dictionary::PronunciationDictionary]
      # @yield [Hash] { features: [[...], ...], phones: ["SIL", "HH", ...] }
      # ====================================================================
      def each_training_sample(mfcc_extractor, dictionary)
        @utterances.each_with_index do |utt, idx|
          begin
            # Load audio
            samples = self.class.load_audio(utt[:audio_path])
            next if samples.nil? || samples.empty?

            # Extract MFCC features
            features = mfcc_extractor.extract(samples)
            next if features.empty?

            # Convert transcript to phoneme sequence
            phones = dictionary.sentence_to_phones(utt[:transcript])
            next if phones.nil?

            yield({
              id: utt[:id],
              features: features,
              phones: phones,
              transcript: utt[:transcript]
            })

            if (idx + 1) % 500 == 0
              RubySpeech.logger.info "  Processed #{idx + 1}/#{@utterances.length} utterances"
            end
          rescue StandardError => e
            RubySpeech.logger.warn "  Error processing #{utt[:id]}: #{e.message}"
            next
          end
        end
      end

      private

      def load_subset(subset_path, subset_name)
        # Find all .trans.txt files recursively
        trans_files = Dir.glob(File.join(subset_path, '**', '*.trans.txt'))

        trans_files.each do |trans_file|
          dir = File.dirname(trans_file)

          File.readlines(trans_file, encoding: 'utf-8').each do |line|
            line = line.strip
            next if line.empty?

            parts = line.split(' ', 2)
            next if parts.length < 2

            utterance_id = parts[0]
            transcript = parts[1].strip

            # Try FLAC first, then WAV
            audio_path = File.join(dir, "#{utterance_id}.flac")
            audio_path = File.join(dir, "#{utterance_id}.wav") unless File.exist?(audio_path)

            next unless File.exist?(audio_path)

            # Extract speaker ID from utterance ID (first number)
            speaker = utterance_id.split('-').first

            @utterances << {
              id: utterance_id,
              audio_path: audio_path,
              transcript: transcript,
              speaker: speaker,
              subset: subset_name
            }
          end
        end
      end

      # Convert audio file to raw PCM using ffmpeg
      def self.load_audio_with_ffmpeg(audio_path, sample_rate)
        require 'tempfile'

        tmpfile = Tempfile.new(['audio', '.raw'])
        tmpfile.close

        # Cross-platform stderr redirect
        devnull = Gem.win_platform? ? '2>NUL' : '2>/dev/null'

        # Find ffmpeg binary — check PATH first, then known Windows install locations
        ffmpeg_bin = find_executable('ffmpeg')
        sox_bin = find_executable('sox')

        if ffmpeg_bin
          # ffmpeg command: convert to 16-bit signed LE mono PCM
          cmd = "\"#{ffmpeg_bin}\" -y -i \"#{audio_path}\" -f s16le -acodec pcm_s16le " \
                "-ar #{sample_rate} -ac 1 \"#{tmpfile.path}\" #{devnull}"

          system(cmd)
        end

        if File.exist?(tmpfile.path) && File.size(tmpfile.path) > 0
          raw_data = File.binread(tmpfile.path)
          samples = raw_data.unpack('s<*')  # signed 16-bit little-endian
        elsif sox_bin
          # Try sox as fallback
          cmd = "\"#{sox_bin}\" \"#{audio_path}\" -t raw -e signed -b 16 -r #{sample_rate} -c 1 \"#{tmpfile.path}\" #{devnull}"
          system(cmd)

          if File.exist?(tmpfile.path) && File.size(tmpfile.path) > 0
            raw_data = File.binread(tmpfile.path)
            samples = raw_data.unpack('s<*')
          else
            RubySpeech.logger.warn "  Could not convert #{audio_path} (need ffmpeg or sox)"
            samples = nil
          end
        else
          RubySpeech.logger.warn "  Could not convert #{audio_path} (need ffmpeg or sox)"
          samples = nil
        end

        tmpfile.unlink
        samples
      end

      # Find an executable by name — checks PATH, then known Windows install locations
      def self.find_executable(name)
        @executable_cache ||= {}
        return @executable_cache[name] if @executable_cache.key?(name)

        # Try PATH first
        where_cmd = Gem.win_platform? ? "where.exe #{name} 2>NUL" : "which #{name} 2>/dev/null"
        result = `#{where_cmd}`.strip.split("\n").first
        if result && !result.empty? && File.exist?(result.strip)
          @executable_cache[name] = result.strip
          return @executable_cache[name]
        end

        # On Windows, search common install locations manually
        # (Dir.glob with ** fails on long/complex Windows paths)
        if Gem.win_platform?
          exe_name = "#{name}.exe"
          search_dirs = [
            File.join(ENV['LOCALAPPDATA'] || '', 'Microsoft', 'WinGet', 'Packages'),
            File.join(ENV['PROGRAMFILES'] || '', name),
            File.join(ENV['PROGRAMFILES(X86)'] || '', name),
            'C:/ffmpeg/bin',
            'C:/tools'
          ]

          search_dirs.each do |dir|
            next unless Dir.exist?(dir)
            found = recursive_find_exe(dir, exe_name, 5)
            if found
              @executable_cache[name] = found
              return found
            end
          end
        end

        @executable_cache[name] = nil
        nil
      end

      # Recursively search for an executable file (avoids Dir.glob ** issues on Windows)
      def self.recursive_find_exe(dir, exe_name, max_depth)
        return nil if max_depth <= 0

        begin
          Dir.entries(dir).each do |entry|
            next if entry == '.' || entry == '..'
            full_path = File.join(dir, entry)

            if entry.downcase == exe_name.downcase && File.file?(full_path)
              return full_path
            end

            if File.directory?(full_path)
              result = recursive_find_exe(full_path, exe_name, max_depth - 1)
              return result if result
            end
          end
        rescue Errno::EACCES, Errno::ENOENT
          # Skip inaccessible directories
        end

        nil
      end

      # Load raw PCM audio (16-bit signed LE)
      def self.load_raw_audio(audio_path)
        File.binread(audio_path).unpack('s<*')
      end
    end
  end
end
