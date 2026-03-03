# frozen_string_literal: true

# ============================================================================
# Vosk FFI Wrapper — Ruby bindings for libvosk via Fiddle (stdlib)
# ============================================================================
# Zero gem dependencies. Uses Ruby's built-in Fiddle to call the Vosk C API.
#
# Vosk is based on Kaldi and provides pre-trained acoustic models for
# high-accuracy speech recognition. This wrapper enables Ruby to use
# Vosk models for real-time and offline ASR.
#
# Usage:
#   require_relative 'lib/vosk/vosk_ffi'
#   model = Vosk::Model.new("models/vosk/vosk-model-small-en-us-0.15")
#   rec   = Vosk::Recognizer.new(model, sample_rate: 16000.0)
#   rec.accept_waveform(pcm_bytes)
#   puts rec.final_result  # => { "text" => "hello world" }
# ============================================================================

require 'fiddle'
require 'fiddle/import'
require 'json'

module Vosk
  # ── Low-level FFI bindings ──────────────────────────────────────────────
  module FFI
    extend Fiddle::Importer

    # Locate libvosk DLL directory
    VOSK_DIR = File.expand_path('../../ext/vosk/vosk-win64-0.3.45', __dir__).tr('/', '\\')

    # On Windows, pre-load dependency DLLs from the same directory
    if RUBY_PLATFORM =~ /mingw|mswin|cygwin/
      %w[libgcc_s_seh-1.dll libwinpthread-1.dll libstdc++-6.dll].each do |dep|
        dep_path = File.join(VOSK_DIR, dep).tr('/', '\\')
        Fiddle.dlopen(dep_path) if File.exist?(dep_path)
      end
    end

    dll_path = File.join(VOSK_DIR, 'libvosk.dll').tr('/', '\\')
    unless File.exist?(dll_path)
      # Fallback search
      dll_path = 'libvosk'
    end

    begin
      dlload dll_path
    rescue Fiddle::DLError => e
      raise LoadError, "Cannot load libvosk: #{e.message}\nSearched: #{dll_path}"
    end

    # ── Model ──
    extern 'void* vosk_model_new(const char*)'
    extern 'void  vosk_model_free(void*)'
    extern 'int   vosk_model_find_word(void*, const char*)'

    # ── Recognizer ──
    extern 'void* vosk_recognizer_new(void*, float)'
    extern 'void* vosk_recognizer_new_grm(void*, float, const char*)'
    extern 'void  vosk_recognizer_set_max_alternatives(void*, int)'
    extern 'void  vosk_recognizer_set_words(void*, int)'
    extern 'void  vosk_recognizer_set_partial_words(void*, int)'

    # ── Audio processing ──
    extern 'int vosk_recognizer_accept_waveform(void*, const char*, int)'

    # ── Results ──
    extern 'const char* vosk_recognizer_result(void*)'
    extern 'const char* vosk_recognizer_partial_result(void*)'
    extern 'const char* vosk_recognizer_final_result(void*)'

    # ── Lifecycle ──
    extern 'void vosk_recognizer_reset(void*)'
    extern 'void vosk_recognizer_free(void*)'

    # ── System ──
    extern 'void vosk_set_log_level(int)'
  end

  # ── High-level Model wrapper ────────────────────────────────────────────
  class Model
    attr_reader :path

    def initialize(model_path)
      @path = model_path
      @ptr = FFI.vosk_model_new(model_path)
      raise "Failed to load Vosk model from #{model_path}" if @ptr.null?
    end

    def find_word(word)
      FFI.vosk_model_find_word(@ptr, word)
    end

    def free
      FFI.vosk_model_free(@ptr) if @ptr && !@ptr.null?
      @ptr = nil
    end

    def to_ptr; @ptr; end
  end

  # ── High-level Recognizer wrapper ───────────────────────────────────────
  class Recognizer
    def initialize(model, sample_rate: 16000.0, grammar: nil)
      @ptr = if grammar
               FFI.vosk_recognizer_new_grm(model.to_ptr, sample_rate.to_f, grammar)
             else
               FFI.vosk_recognizer_new(model.to_ptr, sample_rate.to_f)
             end
      raise "Failed to create Vosk recognizer" if @ptr.null?
    end

    def set_words(enabled)
      FFI.vosk_recognizer_set_words(@ptr, enabled ? 1 : 0)
    end

    def set_max_alternatives(n)
      FFI.vosk_recognizer_set_max_alternatives(@ptr, n)
    end

    # Feed raw PCM bytes (16-bit signed LE)
    # Returns true if silence detected (end of utterance)
    def accept_waveform(data)
      FFI.vosk_recognizer_accept_waveform(@ptr, data, data.bytesize) != 0
    end

    # Get result after silence detection (JSON parsed)
    def result
      json_str = FFI.vosk_recognizer_result(@ptr)
      JSON.parse(json_str.to_s)
    end

    # Get partial result (during speech)
    def partial_result
      json_str = FFI.vosk_recognizer_partial_result(@ptr)
      JSON.parse(json_str.to_s)
    end

    # Get final result (after all audio processed)
    def final_result
      json_str = FFI.vosk_recognizer_final_result(@ptr)
      JSON.parse(json_str.to_s)
    end

    def reset
      FFI.vosk_recognizer_reset(@ptr)
    end

    def free
      FFI.vosk_recognizer_free(@ptr) if @ptr && !@ptr.null?
      @ptr = nil
    end
  end

  # ── Utility: set log level ──────────────────────────────────────────────
  def self.set_log_level(level)
    FFI.vosk_set_log_level(level)
  end

  # ── Utility: load audio file to raw PCM bytes ──────────────────────────
  # Converts any audio format to 16kHz mono 16-bit PCM using ffmpeg
  def self.load_audio_pcm(audio_path, sample_rate: 16000)
    unless File.exist?(audio_path)
      raise "Audio file not found: #{audio_path}"
    end

    # Use ffmpeg to convert to raw PCM (16-bit signed LE, mono, 16kHz)
    abs_path = File.expand_path(audio_path).tr('/', '\\')
    null_dev = RUBY_PLATFORM =~ /mingw|mswin|cygwin/ ? 'NUL' : '/dev/null'
    cmd = "ffmpeg -y -i \"#{abs_path}\" -ar #{sample_rate} -ac 1 -f s16le -acodec pcm_s16le pipe:1 2>#{null_dev}"
    pcm_data = IO.popen(cmd, 'rb') { |io| io.read }

    raise "Failed to decode audio: #{audio_path}" if pcm_data.nil? || pcm_data.empty?
    pcm_data
  end

  # ── Utility: recognize a complete audio file ───────────────────────────
  def self.recognize_file(model_or_path, audio_path, sample_rate: 16000, words: false, n_best: nil)
    model = model_or_path.is_a?(Model) ? model_or_path : Model.new(model_or_path)
    rec = Recognizer.new(model, sample_rate: sample_rate)
    rec.set_words(words)
    rec.set_max_alternatives(n_best) if n_best

    pcm = load_audio_pcm(audio_path, sample_rate: sample_rate)

    # Feed in 4000-byte chunks (250ms at 16kHz 16-bit)
    chunk_size = 4000
    offset = 0
    while offset < pcm.bytesize
      chunk = pcm.byteslice(offset, chunk_size)
      rec.accept_waveform(chunk)
      offset += chunk_size
    end

    result = rec.final_result
    rec.free
    result
  end
end
