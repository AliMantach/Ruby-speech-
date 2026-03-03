# frozen_string_literal: true

# ============================================================================
# Audio Capture — Pure Ruby Microphone Recording
# ============================================================================
#
# Records audio from the system microphone for live speech recognition.
# Uses platform-specific tools (arecord on Linux, sox cross-platform,
# or PowerShell on Windows).
#
# Output: 16-bit signed PCM, 16kHz, mono — same format as training data.
# ============================================================================

module RubySpeech
  module Audio
    class Microphone
      attr_reader :sample_rate, :recording

      # @param sample_rate [Integer] samples per second (default 16000)
      def initialize(sample_rate: 16000)
        @sample_rate = sample_rate
        @recording = false
        @process = nil
        @buffer = []
      end

      # ====================================================================
      # Record audio to a file for a given duration
      #
      # @param output_path [String] path to save raw PCM file
      # @param duration_seconds [Float] how long to record
      # @return [String] path to the recorded file
      # ====================================================================
      def record_to_file(output_path, duration_seconds)
        RubySpeech.logger.info "Recording #{duration_seconds}s of audio to #{output_path}..."

        cmd = build_record_command(output_path, duration_seconds)
        system(cmd)

        if File.exist?(output_path) && File.size(output_path) > 0
          RubySpeech.logger.info "  Recorded #{File.size(output_path)} bytes"
        else
          RubySpeech.logger.error "  Recording failed. Check your audio setup."
        end

        output_path
      end

      # ====================================================================
      # Record audio and return samples directly
      #
      # @param duration_seconds [Float] how long to record
      # @return [Array<Integer>] int16 PCM samples
      # ====================================================================
      def record(duration_seconds)
        require 'tempfile'
        tmpfile = Tempfile.new(['mic', '.raw'])
        tmpfile.close

        record_to_file(tmpfile.path, duration_seconds)

        samples = nil
        if File.exist?(tmpfile.path) && File.size(tmpfile.path) > 0
          samples = File.binread(tmpfile.path).unpack('s<*')
        end

        tmpfile.unlink
        samples || []
      end

      # ====================================================================
      # Start non-blocking recording (for live recognition)
      # Returns an IO object you can read from
      # ====================================================================
      def start_recording
        cmd = build_stream_command
        @process = IO.popen(cmd, 'rb')
        @recording = true
        @process
      end

      # ====================================================================
      # Read a chunk of audio from the live recording stream
      #
      # @param max_samples [Integer] maximum samples to read
      # @return [Array<Integer>] int16 samples, or nil if not recording
      # ====================================================================
      def read_audio(max_samples = 2048)
        return nil unless @recording && @process

        bytes_to_read = max_samples * 2  # 2 bytes per int16 sample
        data = @process.read(bytes_to_read)
        return nil if data.nil? || data.empty?

        data.unpack('s<*')
      end

      # ====================================================================
      # Stop recording
      # ====================================================================
      def stop_recording
        if @process
          Process.kill('TERM', @process.pid) rescue nil
          @process.close rescue nil
          @process = nil
        end
        @recording = false
      end

      private

      def build_record_command(output_path, duration)
        if windows?
          # PowerShell-based recording using .NET (Windows)
          build_windows_record_command(output_path, duration)
        elsif mac?
          # macOS: use sox
          "sox -d -t raw -e signed -b 16 -r #{@sample_rate} -c 1 \"#{output_path}\" trim 0 #{duration} 2>/dev/null"
        else
          # Linux: use arecord
          "arecord -f S16_LE -r #{@sample_rate} -c 1 -d #{duration.ceil} -t raw \"#{output_path}\" 2>/dev/null"
        end
      end

      def build_stream_command
        if windows?
          # On Windows, use sox if available
          "sox -d -t raw -e signed -b 16 -r #{@sample_rate} -c 1 - 2>NUL"
        elsif mac?
          "sox -d -t raw -e signed -b 16 -r #{@sample_rate} -c 1 - 2>/dev/null"
        else
          "arecord -f S16_LE -r #{@sample_rate} -c 1 -t raw - 2>/dev/null"
        end
      end

      def build_windows_record_command(output_path, duration)
        # Use sox on Windows (must be installed and in PATH)
        "sox -d -t raw -e signed -b 16 -r #{@sample_rate} -c 1 \"#{output_path}\" trim 0 #{duration} 2>NUL"
      end

      def windows?
        RUBY_PLATFORM =~ /mswin|mingw|cygwin/
      end

      def mac?
        RUBY_PLATFORM =~ /darwin/
      end
    end
  end
end
